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
        raise EnvironmentError("No OpenAI API key found. Set OPENAI_API_KEY in your Space secrets.")
    return key




@tool
def wiki(query: str) -> str:
    """
    Search Wikipedia and return the article content.
    Use this for any factual or encyclopedic question.
    Args:
        query: The search term.
    Returns:
        Up to 15000 characters of the best matching Wikipedia article.
    """
    try:
        wikipedia.set_lang("en")
        results = wikipedia.search(query)
        if not results:
            return "No Wikipedia results found."
        try:
            page = wikipedia.page(results[0], auto_suggest=False)
        except wikipedia.DisambiguationError as e:
            page = wikipedia.page(e.options[0], auto_suggest=False)
        return page.content[:15000]
    except Exception as e:
        return f"Wikipedia error: {e}"


@tool
def web(url: str) -> str:
    """
    Fetch and extract the readable text content of a webpage.
    Use when you have a specific URL to read.
    Args:
        url: Full URL starting with https://.
    Returns:
        Cleaned page text, up to 15000 characters.
    """
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        r = requests.get(url, timeout=20, headers=headers)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            tag.decompose()
        text = soup.get_text(" ", strip=True)
        text = re.sub(r" {2,}", " ", text)
        return text[:15000]
    except Exception as e:
        return f"Web fetch error: {e}"


@tool
def download_task_file(task_id: str) -> str:
    """
    Download the file attached to a GAIA task and save it locally.
    ALWAYS call this first when a task mentions an attachment or file.
    Args:
        task_id: The GAIA task ID (the long UUID string).
    Returns:
        The local file path where the file was saved (e.g. /tmp/data.csv),
        or "NO_FILE" if there is no attachment, or an error string.
    """
    try:
        url = f"{DEFAULT_API_URL}/files/{task_id}"
        r = requests.get(url, timeout=30)
        if r.status_code == 404:
            return "NO_FILE"
        r.raise_for_status()
        cd = r.headers.get("Content-Disposition", "")
        fname_match = re.search(r'filename[^;=\n]*=\s*["\']?([^"\';\n]+)', cd)
        fname = fname_match.group(1).strip() if fname_match else f"{task_id}.bin"
        local_path = f"/tmp/{fname}"
        with open(local_path, "wb") as f:
            f.write(r.content)
        print(f"[download_task_file] saved {len(r.content)} bytes to {local_path}")
        return local_path
    except Exception as e:
        return f"File download error: {e}"


@tool
def read_file(path: str) -> str:
    """
    Read a local file and return its contents as text.
    Supports: CSV, Excel (.xlsx/.xls), PDF, JSON, audio (mp3/wav/m4a), and plain text.
    For audio files, this automatically transcribes them using Whisper.
    Args:
        path: Absolute local file path returned by download_task_file, e.g. /tmp/data.csv
    Returns:
        File contents as a string, or transcript for audio files.
    """
    if not path or "NO_FILE" in path or path.startswith("File download"):
        return "No file available for this task."
    path = path.strip()
    try:
        if path.endswith(".csv"):
            return pd.read_csv(path).to_string(index=False)
        if path.endswith((".xlsx", ".xls")):
            return pd.read_excel(path).to_string(index=False)
        if path.endswith(".pdf"):
            reader = PdfReader(path)
            return "\n".join(p.extract_text() or "" for p in reader.pages)[:20000]
        if path.endswith(".json"):
            with open(path) as f:
                return json.dumps(json.load(f), indent=2)[:15000]
        if path.endswith((".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm")):
            client = OpenAI(api_key=_get_api_key())
            with open(path, "rb") as f:
                transcript = client.audio.transcriptions.create(model="whisper-1", file=f)
            return transcript.text
        with open(path, "r", errors="replace") as f:
            return f.read()[:15000]
    except Exception as e:
        return f"File read error: {e}"


@tool
def pdf_from_url(url: str) -> str:
    """
    Download and extract text from a PDF at a given URL.
    Args:
        url: Direct URL to a PDF file.
    Returns:
        Extracted text up to 20000 characters.
    """
    try:
        r = requests.get(url, timeout=25)
        r.raise_for_status()
        reader = PdfReader(io.BytesIO(r.content))
        return "\n".join(p.extract_text() or "" for p in reader.pages)[:20000]
    except Exception as e:
        return f"PDF error: {e}"


@tool
def youtube_transcript(video_id: str) -> str:
    """
    Get the full transcript of a YouTube video.
    Args:
        video_id: ONLY the video ID — the part after '?v=' in the URL.
                  Example: for https://youtube.com/watch?v=dQw4w9WgXcQ use 'dQw4w9WgXcQ'.
    Returns:
        Full transcript text.
    """
    try:
        try:
            segments = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
        except Exception:
            segments = YouTubeTranscriptApi.get_transcript(video_id)
        return " ".join(x["text"] for x in segments)
    except Exception as e:
        return f"Transcript error: {e}"


@tool
def image_to_text(path_or_url: str) -> str:
    """
    Analyse an image and extract ALL visible information using GPT-4o vision.
    Use for: reading text in images, interpreting charts, chess board positions,
    tables in screenshots, handwritten notes, diagrams.
    Args:
        path_or_url: Local file path (e.g. /tmp/image.png) or public https:// URL.
    Returns:
        Detailed description with all extracted text, tables, and data.
    """
    try:
        client = OpenAI(api_key=_get_api_key())
        if path_or_url.startswith("http"):
            image_content = {"type": "image_url", "image_url": {"url": path_or_url}}
        else:
            with open(path_or_url, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            ext = path_or_url.rsplit(".", 1)[-1].lower()
            mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
                    "gif": "image/gif", "webp": "image/webp",
                    "bmp": "image/bmp", "tiff": "image/tiff"}.get(ext, "image/png")
            image_content = {"type": "image_url",
                             "image_url": {"url": f"data:{mime};base64,{b64}"}}
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": [
                image_content,
                {"type": "text", "text": (
                    "Analyse this image completely and extract ALL information. "
                    "Reproduce any text verbatim. "
                    "If there is a table, reproduce it in full. "
                    "If there is a chess board, give the FEN string and list all pieces with their squares. "
                    "If there are numbers or data points, list every single one exactly. "
                    "Be exhaustive — missing any detail is a failure."
                )}
            ]}],
            max_tokens=2000
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"Image analysis error: {e}"


@tool
def run_python(code: str) -> str:
    """
    Execute Python code and return the output. Use for:
    - Any arithmetic or mathematical calculation
    - Counting or filtering items in a list
    - String manipulation, parsing, or formatting
    - Sorting, ranking, or aggregating data
    - Any logic needed to reach the final answer
    Always use print() to output your result.
    Args:
        code: Valid Python source code.
    Returns:
        stdout output and the value of the last expression.
    """
    import sys
    from io import StringIO
    buf = StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    result = None
    try:
        lines = code.strip().split("\n")
        exec_part = "\n".join(lines[:-1])
        last_line = lines[-1]
        local_ns: dict = {}
        if exec_part:
            exec(compile(exec_part, "<string>", "exec"), local_ns)
        try:
            result = eval(compile(last_line, "<string>", "eval"), local_ns)
        except SyntaxError:
            exec(compile(last_line, "<string>", "exec"), local_ns)
    except Exception:
        sys.stdout = old_stdout
        return traceback.format_exc()
    finally:
        sys.stdout = old_stdout
    output = buf.getvalue()
    if result is not None:
        output = output + str(result)
    return output.strip() or "(no output)"


# ── System Prompt ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a precise question-answering agent on the GAIA benchmark.
Your ONLY job is to find the correct answer and return it — nothing else.

== STRICT ANSWER FORMAT ==
Return ONLY the bare answer. The auto-grader is exact-match — any extra word = wrong.
- Numbers: digits only. No commas, no units, unless explicitly asked for.
- Lists: comma-separated in the exact order requested.
- Names/titles: exact spelling and capitalisation from the source.
- Dates: match the format the question implies.
- Yes/No: exactly "Yes" or "No".
- No trailing period or punctuation.
- No explanation, no "The answer is", no preamble whatsoever.

== HOW TO SOLVE ==
1. If the question mentions a file/attachment → download_task_file(task_id) FIRST, then read_file(path).
2. If the file is an image → image_to_text(path).
3. If the file is audio → read_file(path) automatically transcribes it.
4. If the question has a YouTube URL → extract the video ID after '?v=', call youtube_transcript(video_id).
5. If the question cites a webpage → web(url) to read it directly.
6. If the question cites a PDF URL → pdf_from_url(url).
7. For factual lookup → wiki(query). If insufficient → web(url) of a specific source.
8. For any calculation or counting → run_python(code).
9. If first search fails → try different search keywords, or DuckDuckGo, then fetch result URLs with web().

NEVER say "I don't know". Keep trying with different tool combinations until you have the answer.
"""


# ── Agent class ────────────────────────────────────────────────────────────────

class BasicAgent:
    def __init__(self):
        self.model = LiteLLMModel(
            model_id="openai/gpt-4o",
            temperature=0.0,
            api_key=_get_api_key(),
        )

    def __call__(self, question: str, task_id: str = "") -> str:
        agent = CodeAgent(
            model=self.model,
            tools=[
                DuckDuckGoSearchTool(),
                wiki,
                web,
                download_task_file,
                read_file,
                pdf_from_url,
                youtube_transcript,
                run_python,
                image_to_text,
            ],
            max_steps=20,
            additional_authorized_imports=[
                "re", "math", "json", "pandas",
                "collections", "itertools", "statistics",
                "datetime", "unicodedata", "string",
            ]
        )

        task_hint = f"\nTask ID (pass to download_task_file if needed): {task_id}" if task_id else ""
        prompt = f"""{SYSTEM_PROMPT}

== QUESTION =={task_hint}
{question}

Return ONLY the final answer, nothing else."""

        try:
            result = agent.run(prompt)
            answer = str(result).strip()
            
            answer = re.sub(r"^```[^\n]*\n?", "", answer)
            answer = re.sub(r"\n?```$", "", answer)
            answer = answer.strip()
            print(f"[agent] task={task_id!r}  answer={answer!r}")
            return answer
        except Exception as e:
            print(f"[agent] task={task_id!r}  error={e}")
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