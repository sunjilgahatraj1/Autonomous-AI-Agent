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

@tool
def wiki(query: str) -> str:
    """
    Look up a topic on Wikipedia. Use for factual, encyclopedic questions.
    Args:
        query: Search term for Wikipedia.
    Returns:
        First 15 000 characters of the best-matching article.
    """
    try:
        wikipedia.set_lang("en")
        title = wikipedia.search(query)[0]
        return wikipedia.page(title, auto_suggest=False).content[:15000]
    except Exception as e:
        return f"Wikipedia error: {e}"


@tool
def web(url: str) -> str:
    """
    Fetch and extract readable text from any webpage.
    Args:
        url: Full URL including https://.
    Returns:
        Cleaned page text (up to 15 000 chars).
    """
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; GAIABot/1.0)"}
        html = requests.get(url, timeout=15, headers=headers).text
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        text = soup.get_text(" ", strip=True)
        # Collapse whitespace
        text = re.sub(r"\s{2,}", " ", text)
        return text[:15000]
    except Exception as e:
        return f"Web fetch error: {e}"


@tool
def download_task_file(task_id: str, api_url: str = DEFAULT_API_URL) -> str:
    """
    Download a file attached to a GAIA task and save it locally.
    Args:
        task_id: The GAIA task ID whose file you want.
        api_url: Base URL of the GAIA scoring API.
    Returns:
        Local file path where the file was saved, or an error message.
    """
    try:
        url = f"{api_url}/files/{task_id}"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        # Try to get filename from headers
        cd = r.headers.get("Content-Disposition", "")
        fname_match = re.search(r'filename="?([^";\n]+)"?', cd)
        fname = fname_match.group(1) if fname_match else f"{task_id}_file"
        local_path = f"/tmp/{fname}"
        with open(local_path, "wb") as f:
            f.write(r.content)
        return local_path
    except Exception as e:
        return f"File download error: {e}"


@tool
def read_file(path: str) -> str:
    """
    Read a local file. Supports CSV, Excel, plain text, and PDF.
    Args:
        path: Local file path.
    Returns:
        File contents as a string.
    """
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
        # Plain text fallback
        with open(path, "r", errors="replace") as f:
            return f.read()[:15000]
    except Exception as e:
        return f"File read error: {e}"


@tool
def pdf_from_url(url: str) -> str:
    """
    Download and extract text from a PDF at the given URL.
    Args:
        url: Direct URL to a PDF.
    Returns:
        Extracted text (up to 20 000 chars).
    """
    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        reader = PdfReader(io.BytesIO(r.content))
        return "\n".join(p.extract_text() or "" for p in reader.pages)[:20000]
    except Exception as e:
        return f"PDF error: {e}"


@tool
def youtube_transcript(video_id: str) -> str:
    """
    Get the English transcript of a YouTube video.
    Args:
        video_id: YouTube video ID (the part after ?v=, NOT the full URL).
    Returns:
        Transcript text (first 300 segments).
    """
    try:
        segments = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
        return " ".join(x["text"] for x in segments[:300])
    except Exception as e:
        return f"Transcript error: {e}"


@tool
def run_python(code: str) -> str:
    """
    Execute a Python snippet and return stdout + the value of the last expression.
    Safe for math, data wrangling, string manipulation, chess analysis.
    Args:
        code: Valid Python source code.
    Returns:
        Output string or error traceback.
    """
    import sys
    import traceback
    from io import StringIO

    old_stdout = sys.stdout
    sys.stdout = buf = StringIO()
    result = None
    try:
        # Separate last expression so we can eval it
        lines = code.strip().split("\n")
        exec_part = "\n".join(lines[:-1])
        last = lines[-1]
        local_ns: dict = {}
        if exec_part:
            exec(exec_part, local_ns)
        try:
            result = eval(last, local_ns)
        except SyntaxError:
            exec(last, local_ns)
    except Exception:
        sys.stdout = old_stdout
        return traceback.format_exc()
    finally:
        sys.stdout = old_stdout

    output = buf.getvalue()
    if result is not None:
        output += str(result)
    return output or "(no output)"


@tool
def image_to_text(path_or_url: str) -> str:
    """
    Describe or extract text from an image using Claude vision.
    Accepts a local file path or a public URL.
    Args:
        path_or_url: Local path or https:// URL to an image.
    Returns:
        Claude's description / extracted text of the image.
    """
    try:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API"))

        if path_or_url.startswith("http"):
            content = [
                {"type": "image_url", "image_url": {"url": path_or_url}},
                {"type": "text", "text": "Describe this image in full detail. Extract any text, numbers, chess positions, tables, or structured information verbatim."}
            ]
        else:
            with open(path_or_url, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            ext = path_or_url.rsplit(".", 1)[-1].lower()
            mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
                    "gif": "image/gif", "webp": "image/webp"}.get(ext, "image/png")
            content = [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                {"type": "text", "text": "Describe this image in full detail. Extract any text, numbers, chess positions, tables, or structured information verbatim."}
            ]

        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": content}],
            max_tokens=1000
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"Image analysis error: {e}"



SYSTEM_PROMPT = """You are a high-precision agent solving GAIA benchmark tasks.

ANSWER FORMAT RULES (non-negotiable):
- Output ONLY the final answer — no explanations, no preamble, no punctuation after.
- Numbers: digits only, no commas, no units unless the question explicitly asks for them.
- Lists: comma-separated values in the order requested.
- Names: exactly as they appear in the source (correct capitalisation).
- Dates: use the format the question implies (e.g. "January 5, 2023" or "2023-01-05").
- Yes/No questions: exactly "Yes" or "No".

TOOL USAGE RULES:
1. ALWAYS use tools — never answer from memory alone.
2. For factual questions: wiki → web (if wiki insufficient) → DuckDuckGo.
3. For files/attachments: call download_task_file(task_id) first, then read_file(path).
4. For images: call image_to_text(path_or_url).
5. For YouTube links: extract the video ID and call youtube_transcript(video_id).
6. For arithmetic, counting, or code tasks: use run_python.
7. For PDFs at a URL: call pdf_from_url(url).
8. When a web page is cited: call web(url) to read it directly.
9. Cross-check surprising answers with a second source before finalising.

NEVER guess. If you cannot find the answer after exhausting tools, say "I don't know" — do NOT fabricate.
"""


class BasicAgent:
    def __init__(self):
        def __init__(self):
        api_key = os.getenv("OPENAI_API")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API is not set. Add it to your Space secrets."
            )
        self.api_key = api_key
        self.model = LiteLLMModel(
            model_id="openai/gpt-4o",
            temperature=0.0,
            api_key=api_key,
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
            max_steps=15,
            additional_authorized_imports=[
                "re", "math", "json", "pandas", "chess",
                "collections", "itertools", "statistics",
                "datetime", "unicodedata"
            ]
        )

        # Inject task_id into the prompt so the agent can download attachments
        task_hint = f"\nTask ID (for file downloads): {task_id}" if task_id else ""

        prompt = f"""{SYSTEM_PROMPT}

Question:{task_hint}
{question}"""

        try:
            result = agent.run(prompt)
            answer = str(result).strip()
            # Strip any accidental markdown fencing
            answer = re.sub(r"^```.*?```$", "", answer, flags=re.DOTALL).strip()
            return answer
        except Exception as e:
            # Return empty string — never fabricate from the question text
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