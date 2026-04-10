import os
import gradio as gr
import requests
import inspect
import pandas as pd
import re
from openai import OpenAI
from duckduckgo_search import DDGS
from youtube_transcript_api import YouTubeTranscriptApi
import wikipedia
from bs4 import BeautifulSoup
from pypdf import PdfReader
import io
from smolagents import CodeAgent, LiteLLMModel, DuckDuckGoSearchTool, tool
import math
import json
import base64


# (Keep Constants as is)
# --- Constants ---
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"

def _key() -> str:
    k = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API")
    if not k:
        raise EnvironmentError("Set OPENAI_API_KEY in Space secrets.")
    return k

def _oai() -> OpenAI:
    return OpenAI(api_key=_key())




def fetch_task_file(task_id: str) -> str:
    """Download attachment. Returns local path or ''."""
    try:
        r = requests.get(f"{DEFAULT_API_URL}/files/{task_id}", timeout=30)
        if r.status_code == 404:
            return ""
        r.raise_for_status()
        cd = r.headers.get("Content-Disposition", "")
        m = re.search(r'filename[^;=\n]*=\s*["\']?([^"\';\n]+)', cd)
        fname = m.group(1).strip() if m else f"{task_id}.bin"
        path = f"/tmp/{fname}"
        with open(path, "wb") as f:
            f.write(r.content)
        print(f"[file] → {path} ({len(r.content)} B)")
        return path
    except Exception as e:
        print(f"[file] failed: {e}")
        return ""


def _ext(path: str) -> str:
    return path.rsplit(".", 1)[-1].lower() if "." in path else ""


def prepare_file_context(path: str) -> dict:
    """
    Returns a dict with keys:
      type: 'image' | 'audio' | 'code' | 'data' | 'text' | ''
      content: string content (transcript / file text / code)
      path: original path
    """
    if not path:
        return {"type": "", "content": "", "path": ""}
    ext = _ext(path)

    if ext in ("png", "jpg", "jpeg", "gif", "webp", "bmp", "tiff"):
        return {"type": "image", "content": "", "path": path}

    if ext in ("mp3", "wav", "m4a", "ogg", "flac", "webm", "aac"):
        try:
            with open(path, "rb") as f:
                transcript = _oai().audio.transcriptions.create(model="whisper-1", file=f).text
            return {"type": "audio", "content": transcript, "path": path}
        except Exception as e:
            return {"type": "audio", "content": f"Transcription error: {e}", "path": path}

    if ext == "py":
        with open(path, "r", errors="replace") as f:
            return {"type": "code", "content": f.read(), "path": path}

    if ext == "csv":
        try:
            return {"type": "data", "content": pd.read_csv(path).to_string(index=False)[:6000], "path": path}
        except Exception as e:
            return {"type": "data", "content": str(e), "path": path}

    if ext in ("xlsx", "xls"):
        try:
            # Read ALL sheets
            xf = pd.ExcelFile(path)
            parts = []
            for sheet in xf.sheet_names:
                df = xf.parse(sheet)
                parts.append(f"=== Sheet: {sheet} ===\n{df.to_string(index=False)}")
            return {"type": "data", "content": "\n\n".join(parts)[:8000], "path": path}
        except Exception as e:
            return {"type": "data", "content": str(e), "path": path}

    if ext == "pdf":
        try:
            reader = PdfReader(path)
            text = "\n".join(p.extract_text() or "" for p in reader.pages)
            return {"type": "text", "content": text[:8000], "path": path}
        except Exception as e:
            return {"type": "text", "content": str(e), "path": path}

    if ext == "json":
        try:
            with open(path) as f:
                return {"type": "text", "content": json.dumps(json.load(f), indent=2)[:6000], "path": path}
        except Exception as e:
            return {"type": "text", "content": str(e), "path": path}


    try:
        with open(path, "r", errors="replace") as f:
            return {"type": "text", "content": f.read()[:6000], "path": path}
    except Exception as e:
        return {"type": "text", "content": str(e), "path": path}




def resolve_with_gpt4o(question: str, file_ctx: dict) -> str | None:
    """
    For tasks involving images, audio, code execution, or data files,
    call GPT-4o directly with full context and return the answer.
    Returns None if this function doesn't apply.
    """
    ftype = file_ctx.get("type", "")
    content = file_ctx.get("content", "")
    path = file_ctx.get("path", "")

    system = (
        "You are a precise answer extractor for the GAIA benchmark. "
        "Return ONLY the final answer — no explanation, no preamble. "
        "Numbers: digits only unless units asked. Lists: comma-separated. "
        "No trailing punctuation."
    )


    if ftype == "image":
        try:
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            ext = _ext(path)
            mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
                    "gif": "image/gif", "webp": "image/webp"}.get(ext, "image/png")
            resp = _oai().chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        {"type": "text", "text": question}
                    ]}
                ],
                max_tokens=500,
                temperature=0,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"[gpt4o image] {e}")
            return None


    if ftype == "audio":
        try:
            resp = _oai().chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": (
                        f"Audio transcript:\n{content}\n\nQuestion: {question}"
                    )}
                ],
                max_tokens=300,
                temperature=0,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"[gpt4o audio] {e}")
            return None


    if ftype == "code":
        try:
            with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as tmp:
                tmp.write(content)
                tmp_path = tmp.name
            result = subprocess.run(
                ["python3", tmp_path],
                capture_output=True, text=True, timeout=30
            )
            output = (result.stdout + result.stderr).strip()
            print(f"[code exec] output: {output[:300]}")
            
            resp = _oai().chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": (
                        f"The Python code produced this output:\n{output}\n\n"
                        f"Question: {question}\n"
                        "Return only the final answer."
                    )}
                ],
                max_tokens=100,
                temperature=0,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"[code exec] {e}")
            return None

    if ftype == "data":
        try:
            resp = _oai().chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": (
                        f"Data file contents:\n{content}\n\nQuestion: {question}"
                    )}
                ],
                max_tokens=300,
                temperature=0,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"[gpt4o data] {e}")
            return None


    if ftype == "text" and content:
        try:
            resp = _oai().chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": (
                        f"Document content:\n{content}\n\nQuestion: {question}"
                    )}
                ],
                max_tokens=300,
                temperature=0,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"[gpt4o text] {e}")
            return None

    return None  



@tool
def wiki(query: str) -> str:
    """Search Wikipedia for factual information.
    Args:
        query: search term
    Returns:
        Article text (up to 4000 chars)
    """
    try:
        wikipedia.set_lang("en")
        results = wikipedia.search(query)
        if not results:
            return "No results."
        try:
            page = wikipedia.page(results[0], auto_suggest=False)
        except wikipedia.DisambiguationError as e:
            page = wikipedia.page(e.options[0], auto_suggest=False)
        return page.content[:4000]
    except Exception as e:
        return f"Wiki error: {e}"


@tool
def web(url: str) -> str:
    """Fetch readable text from a webpage.
    Args:
        url: full https:// URL
    Returns:
        Page text (up to 4000 chars)
    """
    try:
        r = requests.get(url, timeout=15,
                         headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        text = re.sub(r" {2,}", " ", soup.get_text(" ", strip=True))
        return text[:4000]
    except Exception as e:
        return f"Web error: {e}"


@tool
def pdf_from_url(url: str) -> str:
    """Extract text from a PDF at a URL.
    Args:
        url: direct PDF URL
    Returns:
        Text (up to 6000 chars)
    """
    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        reader = PdfReader(io.BytesIO(r.content))
        return "\n".join(p.extract_text() or "" for p in reader.pages)[:6000]
    except Exception as e:
        return f"PDF error: {e}"


@tool
def youtube_transcript(video_id: str) -> str:
    """Get transcript of a YouTube video.
    Args:
        video_id: just the ID, e.g. 'L1vXCYZAYYM' (NOT the full URL)
    Returns:
        Full transcript
    """
    try:
        try:
            segs = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
        except Exception:
            segs = YouTubeTranscriptApi.get_transcript(video_id)
        return " ".join(x["text"] for x in segs)[:6000]
    except Exception as e:
        return f"Transcript error: {e}"


@tool
def image_to_text(path_or_url: str) -> str:
    """Extract all information from an image using GPT-4o vision.
    Args:
        path_or_url: local path or https:// URL
    Returns:
        All text, tables, chess positions, numbers found in the image
    """
    try:
        client = _oai()
        if path_or_url.startswith("http"):
            img = {"type": "image_url", "image_url": {"url": path_or_url}}
        else:
            with open(path_or_url, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            ext = _ext(path_or_url)
            mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
                    "gif": "image/gif", "webp": "image/webp"}.get(ext, "image/png")
            img = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": [
                img,
                {"type": "text", "text":
                    "Extract ALL text, numbers, tables, and chess piece positions verbatim. Be exhaustive."}
            ]}],
            max_tokens=1000,
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"Image error: {e}"


@tool
def run_python(code: str) -> str:
    """Execute Python code for calculations, counting, string ops, data analysis.
    Args:
        code: Python code. Use print() for output.
    Returns:
        stdout output or error
    """
    import sys
    import traceback as tb
    from io import StringIO
    buf = StringIO()
    old = sys.stdout
    sys.stdout = buf
    result = None
    try:
        lines = code.strip().split("\n")
        body, last = "\n".join(lines[:-1]), lines[-1]
        ns: dict = {}
        if body:
            exec(compile(body, "<c>", "exec"), ns)
        try:
            result = eval(compile(last, "<c>", "eval"), ns)
        except SyntaxError:
            exec(compile(last, "<c>", "exec"), ns)
    except Exception:
        sys.stdout = old
        return tb.format_exc()
    finally:
        sys.stdout = old
    out = buf.getvalue()
    if result is not None:
        out += str(result)
    return out.strip() or "(no output)"




SYSTEM_PROMPT = """You solve GAIA benchmark questions. Return ONLY the final answer — nothing else.

FORMAT RULES (auto-graded exact match):
- Numbers: digits only, no commas, no units unless asked
- Lists: comma-separated in the order requested  
- Names: exact capitalisation from the source
- Yes/No: exactly "Yes" or "No"
- No trailing punctuation, no explanation

TOOLS:
- wiki(query) — encyclopedic facts
- web(url) — read a specific webpage
- pdf_from_url(url) — read a PDF
- youtube_transcript(video_id) — video_id is ONLY the ID after ?v= e.g. 'L1vXCYZAYYM'
- image_to_text(path_or_url) — extract info from images
- run_python(code) — calculations and counting
- DuckDuckGo — web search

Always search before answering. Never say "I cannot" or "not available"."""




class BasicAgent:
    def __init__(self):
        self.model = LiteLLMModel(
            model_id="openai/gpt-4o-mini",
            temperature=0.0,
            api_key=_key(),
        )

    def __call__(self, question: str, task_id: str = "", file_path: str = "") -> str:

        # 1. Prepare file context
        file_ctx = prepare_file_context(file_path)
        print(f"[agent] file type={file_ctx['type']!r} path={file_path!r}")

        
        if file_ctx["type"]:
            answer = resolve_with_gpt4o(question, file_ctx)
            if answer:
                answer = answer.strip().strip("`").strip()
                print(f"[direct] task={task_id!r} → {answer!r}")
                return answer

        
        agent = CodeAgent(
            model=self.model,
            tools=[
                DuckDuckGoSearchTool(),
                wiki,
                web,
                pdf_from_url,
                youtube_transcript,
                run_python,
                image_to_text,
            ],
            max_steps=8,
            additional_authorized_imports=[
                "re", "math", "json", "pandas",
                "collections", "itertools", "statistics",
                "datetime", "unicodedata",
            ]
        )

        try:
            result = agent.run(f"{SYSTEM_PROMPT}\n\nQuestion: {question}\n\nAnswer:")
            answer = str(result).strip()
            answer = re.sub(r"^```[^\n]*\n?", "", answer)
            answer = re.sub(r"\n?```$", "", answer)
            answer = answer.strip()
            print(f"[agent] task={task_id!r} → {answer!r}")
            return answer
        except Exception as e:
            print(f"[agent ERROR] task={task_id!r}: {e}")
            traceback.print_exc()
            return ""
            
def run_and_submit_all( profile: gr.OAuthProfile | None):
    """
    Fetches all questions, runs the BasicAgent on them, submits all answers,
    and displays the results.
    """
    # --- Determine HF Space Runtime URL and Repo URL ---
    space_id = os.getenv("SPACE_ID") # Get the SPACE_ID for sending link to the code

    if profile:
        username= f"{profile.username}"
        print(f"User logged in: {username}")
    else:
        print("User not logged in.")
        return "Please Login to Hugging Face with the button.", None

    api_url = DEFAULT_API_URL
    questions_url = f"{api_url}/questions"
    submit_url = f"{api_url}/submit"

    # 1. Instantiate Agent ( modify this part to create your agent)
    try:
        agent = BasicAgent()
    except Exception as e:
        print(f"Error instantiating agent: {e}")
        return f"Error initializing agent: {e}", None
    # In the case of an app running as a hugging Face space, this link points toward your codebase ( usefull for others so please keep it public)
    agent_code = f"https://huggingface.co/spaces/{space_id}/tree/main"
    print(agent_code)

    # 2. Fetch Questions
    print(f"Fetching questions from: {questions_url}")
    try:
        response = requests.get(questions_url, timeout=15)
        response.raise_for_status()
        questions_data = response.json()
        if not questions_data:
             print("Fetched questions list is empty.")
             return "Fetched questions list is empty or invalid format.", None
        print(f"Fetched {len(questions_data)} questions.")
    except requests.exceptions.RequestException as e:
        print(f"Error fetching questions: {e}")
        return f"Error fetching questions: {e}", None
    except requests.exceptions.JSONDecodeError as e:
         print(f"Error decoding JSON response from questions endpoint: {e}")
         print(f"Response text: {response.text[:500]}")
         return f"Error decoding server response for questions: {e}", None
    except Exception as e:
        print(f"An unexpected error occurred fetching questions: {e}")
        return f"An unexpected error occurred fetching questions: {e}", None

    # 3. Run your Agent
    results_log = []
    answers_payload = []
    print(f"Running agent on {len(questions_data)} questions...")
    for item in questions_data:
        task_id = item.get("task_id")
        question_text = item.get("question")
        if not task_id or question_text is None:
            print(f"Skipping item with missing task_id or question: {item}")
            continue
        try:
            submitted_answer = agent(question_text)
            answers_payload.append({"task_id": task_id, "submitted_answer": submitted_answer})
            results_log.append({"Task ID": task_id, "Question": question_text, "Submitted Answer": submitted_answer})
        except Exception as e:
             print(f"Error running agent on task {task_id}: {e}")
             results_log.append({"Task ID": task_id, "Question": question_text, "Submitted Answer": f"AGENT ERROR: {e}"})

    if not answers_payload:
        print("Agent did not produce any answers to submit.")
        return "Agent did not produce any answers to submit.", pd.DataFrame(results_log)

    # 4. Prepare Submission 
    submission_data = {"username": username.strip(), "agent_code": agent_code, "answers": answers_payload}
    status_update = f"Agent finished. Submitting {len(answers_payload)} answers for user '{username}'..."
    print(status_update)

    # 5. Submit
    print(f"Submitting {len(answers_payload)} answers to: {submit_url}")
    try:
        response = requests.post(submit_url, json=submission_data, timeout=60)
        response.raise_for_status()
        result_data = response.json()
        final_status = (
            f"Submission Successful!\n"
            f"User: {result_data.get('username')}\n"
            f"Overall Score: {result_data.get('score', 'N/A')}% "
            f"({result_data.get('correct_count', '?')}/{result_data.get('total_attempted', '?')} correct)\n"
            f"Message: {result_data.get('message', 'No message received.')}"
        )
        print("Submission successful.")
        results_df = pd.DataFrame(results_log)
        return final_status, results_df
    except requests.exceptions.HTTPError as e:
        error_detail = f"Server responded with status {e.response.status_code}."
        try:
            error_json = e.response.json()
            error_detail += f" Detail: {error_json.get('detail', e.response.text)}"
        except requests.exceptions.JSONDecodeError:
            error_detail += f" Response: {e.response.text[:500]}"
        status_message = f"Submission Failed: {error_detail}"
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df
    except requests.exceptions.Timeout:
        status_message = "Submission Failed: The request timed out."
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df
    except requests.exceptions.RequestException as e:
        status_message = f"Submission Failed: Network error - {e}"
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df
    except Exception as e:
        status_message = f"An unexpected error occurred during submission: {e}"
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df


# --- Build Gradio Interface using Blocks ---
with gr.Blocks() as demo:
    gr.Markdown("# Basic Agent Evaluation Runner")
    gr.Markdown(
        """
        **Instructions:**

        1.  Please clone this space, then modify the code to define your agent's logic, the tools, the necessary packages, etc ...
        2.  Log in to your Hugging Face account using the button below. This uses your HF username for submission.
        3.  Click 'Run Evaluation & Submit All Answers' to fetch questions, run your agent, submit answers, and see the score.

        ---
        **Disclaimers:**
        Once clicking on the "submit button, it can take quite some time ( this is the time for the agent to go through all the questions).
        This space provides a basic setup and is intentionally sub-optimal to encourage you to develop your own, more robust solution. For instance for the delay process of the submit button, a solution could be to cache the answers and submit in a seperate action or even to answer the questions in async.
        """
    )

    gr.LoginButton()

    run_button = gr.Button("Run Evaluation & Submit All Answers")

    status_output = gr.Textbox(label="Run Status / Submission Result", lines=5, interactive=False)
    # Removed max_rows=10 from DataFrame constructor
    results_table = gr.DataFrame(label="Questions and Agent Answers", wrap=True)

    run_button.click(
        fn=run_and_submit_all,
        outputs=[status_output, results_table]
    )

if __name__ == "__main__":
    print("\n" + "-"*30 + " App Starting " + "-"*30)
    # Check for SPACE_HOST and SPACE_ID at startup for information
    space_host_startup = os.getenv("SPACE_HOST")
    space_id_startup = os.getenv("SPACE_ID") # Get SPACE_ID at startup

    if space_host_startup:
        print(f"✅ SPACE_HOST found: {space_host_startup}")
        print(f"   Runtime URL should be: https://{space_host_startup}.hf.space")
    else:
        print("ℹ️  SPACE_HOST environment variable not found (running locally?).")

    if space_id_startup: # Print repo URLs if SPACE_ID is found
        print(f"✅ SPACE_ID found: {space_id_startup}")
        print(f"   Repo URL: https://huggingface.co/spaces/{space_id_startup}")
        print(f"   Repo Tree URL: https://huggingface.co/spaces/{space_id_startup}/tree/main")
    else:
        print("ℹ️  SPACE_ID environment variable not found (running locally?). Repo URL cannot be determined.")

    print("-"*(60 + len(" App Starting ")) + "\n")

    print("Launching Gradio Interface for Basic Agent Evaluation...")
    demo.launch(debug=True, share=False)