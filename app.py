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

def _get_api_key() -> str:
    key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API")
    if not key:
        raise EnvironmentError("Set OPENAI_API_KEY in your Space secrets.")
    return key



def fetch_task_file(task_id: str) -> str:
    """Download attachment for a task. Returns local path or empty string."""
    try:
        url = f"{DEFAULT_API_URL}/files/{task_id}"
        r = requests.get(url, timeout=30)
        if r.status_code == 404:
            return ""
        r.raise_for_status()
        cd = r.headers.get("Content-Disposition", "")
        m = re.search(r'filename[^;=\n]*=\s*["\']?([^"\';\n]+)', cd)
        fname = m.group(1).strip() if m else f"{task_id}.bin"
        path = f"/tmp/{fname}"
        with open(path, "wb") as f:
            f.write(r.content)
        print(f"[file] downloaded → {path} ({len(r.content)} bytes)")
        return path
    except Exception as e:
        print(f"[file] download failed: {e}")
        return ""


def read_file_content(path: str) -> str:
    """Read any supported file type into a string."""
    if not path:
        return ""
    try:
        if path.endswith(".csv"):
            return pd.read_csv(path).to_string(index=False)[:8000]
        if path.endswith((".xlsx", ".xls")):
            return pd.read_excel(path).to_string(index=False)[:8000]
        if path.endswith(".pdf"):
            reader = PdfReader(path)
            return "\n".join(p.extract_text() or "" for p in reader.pages)[:8000]
        if path.endswith(".json"):
            with open(path) as f:
                return json.dumps(json.load(f), indent=2)[:8000]
        if path.endswith((".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm")):
            client = OpenAI(api_key=_get_api_key())
            with open(path, "rb") as f:
                return client.audio.transcriptions.create(model="whisper-1", file=f).text
        if path.endswith((".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")):
            return ""   # handled separately via image_to_text
        with open(path, "r", errors="replace") as f:
            return f.read()[:8000]
    except Exception as e:
        return f"File read error: {e}"




@tool
def wiki(query: str) -> str:
    """Search Wikipedia. Use for factual/encyclopedic questions.
    Args:
        query: search term
    Returns:
        Article text (up to 5000 chars)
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
        return page.content[:5000]
    except Exception as e:
        return f"Wiki error: {e}"


@tool
def web(url: str) -> str:
    """Fetch readable text from a webpage.
    Args:
        url: full https:// URL
    Returns:
        Page text (up to 5000 chars)
    """
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, timeout=15, headers=headers)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        text = re.sub(r" {2,}", " ", soup.get_text(" ", strip=True))
        return text[:5000]
    except Exception as e:
        return f"Web error: {e}"


@tool
def pdf_from_url(url: str) -> str:
    """Extract text from a PDF URL.
    Args:
        url: direct PDF URL
    Returns:
        Extracted text (up to 8000 chars)
    """
    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        reader = PdfReader(io.BytesIO(r.content))
        return "\n".join(p.extract_text() or "" for p in reader.pages)[:8000]
    except Exception as e:
        return f"PDF error: {e}"


@tool
def youtube_transcript(video_id: str) -> str:
    """Get YouTube video transcript.
    Args:
        video_id: the ID after ?v= in the URL (e.g. 'dQw4w9WgXcQ')
    Returns:
        Transcript text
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
    Use for images, charts, chess boards, screenshots with text.
    Args:
        path_or_url: local file path or https:// URL
    Returns:
        Full description with all extracted text and data
    """
    try:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API"))
        if path_or_url.startswith("http"):
            img = {"type": "image_url", "image_url": {"url": path_or_url}}
        else:
            with open(path_or_url, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            ext = path_or_url.rsplit(".", 1)[-1].lower()
            mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
                    "gif": "image/gif", "webp": "image/webp"}.get(ext, "image/png")
            img = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": [
                img,
                {"type": "text", "text": "Extract ALL text, numbers, tables, chess positions verbatim. Be exhaustive."}
            ]}],
            max_tokens=1000
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"Image error: {e}"


@tool
def run_python(code: str) -> str:
    """Run Python for calculations, counting, string manipulation, data analysis.
    Args:
        code: Python code. Use print() for output.
    Returns:
        stdout output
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




SYSTEM_PROMPT = """You are a GAIA benchmark solver. Return ONLY the final answer — no explanation.

FORMAT:
- Numbers: digits only, no commas, no units unless asked
- Lists: comma-separated in requested order
- Names: exact capitalisation from source
- Yes/No: exactly "Yes" or "No"
- No trailing punctuation

TOOLS: wiki, web, pdf_from_url, youtube_transcript, image_to_text, run_python, DuckDuckGo
- Factual → wiki first, then web/DuckDuckGo
- Math/counting → run_python
- YouTube URL → youtube_transcript(video_id only, not full URL)
- PDF URL → pdf_from_url
- Webpage → web(url)
- Image → image_to_text(path)

Keep searches targeted. Return the answer as a plain string."""




class BasicAgent:
    def __init__(self):
        self.model = LiteLLMModel(
            model_id="openai/gpt-4o-mini",  
            temperature=0.0,
            api_key=_get_api_key(),
        )

    def __call__(self, question: str, task_id: str = "", file_path: str = "") -> str:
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

        
        file_context = ""
        if file_path:
            ext = file_path.rsplit(".", 1)[-1].lower() if "." in file_path else ""
            if ext in ("png", "jpg", "jpeg", "gif", "webp", "bmp"):
                file_context = f"\nThe task has an image attachment at: {file_path}\nUse image_to_text('{file_path}') to read it."
            else:
                content = read_file_content(file_path)
                if content:
                    file_context = f"\nFile attachment content:\n{content}"

        prompt = f"""{SYSTEM_PROMPT}

Question: {question}{file_context}

Answer:"""

        try:
            result = agent.run(prompt)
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