# app.py
import streamlit as st
from openai import OpenAI
import json, re, traceback, subprocess, sys, tempfile, shutil, ast, textwrap, time, os

# ---------------------------
# CONFIG
# ---------------------------
st.set_page_config(page_title="Feature Engineering Tutor — MCQs & Labs", layout="wide")
client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

# ---------------------------
# STYLES
# ---------------------------
st.markdown("""
<style>
.section-box, .question-box, .result-box {
    background: rgba(255,255,255,0.95); padding: 18px; border-radius: 12px; margin-bottom: 18px;
}
.header { text-align:center; margin-bottom:6px; }
.subtitle { text-align:center; color:#111827; margin-bottom:18px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------
# LOGO
# ---------------------------
def load_base64(path):
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except:
        return None

logo1 = load_base64("logo.png")
logo2 = load_base64("logo2.png")
if logo1 or logo2:
    html = "<div style='text-align:center;margin-bottom:12px;'>"
    if logo1: html += f"<img src='data:image/png;base64,{logo1}' width='140' style='margin-right:12px;'>"
    if logo2: html += f"<img src='data:image/png;base64,{logo2}' width='140'>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

st.markdown("<div class='header'><h1>📘 Feature Engineering Tutor</h1></div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Dynamic MCQs & Labs powered by OpenAI</div>", unsafe_allow_html=True)

# ---------------------------
# TOPICS
# ---------------------------
FEATURE_TOPICS = [
    "Scaling & Normalization", "Outlier Handling", "Missing Value Imputation",
    "Binning / Discretization", "Encoding Categorical Data", "Target Encoding & Mean Encoding",
    "Feature Interaction", "Polynomial Features", "Log & Power Transforms",
    "Box-Cox & Yeo-Johnson", "Date-Time Feature Extraction", "Aggregations & Group Features",
    "Text Vectorization (TF-IDF, embeddings)", "Image Feature Extraction (HOG, CNN features)",
    "Dimensionality Reduction (PCA, t-SNE)", "Feature Selection (Filter/Wrapper/Embedded)",
    "Feature Scaling for Time Series", "Window / Rolling Features",
    "Domain-specific Feature Creation", "Feature Hashing"
]
choice = st.sidebar.selectbox("Choose topic", FEATURE_TOPICS)

# ---------------------------
# SESSION STATE INIT
# ---------------------------
for key in ["topic_explanation","deep_explanation","mcqs","labs","mcq_attempts","mcq_index",
            "lab_list","lab_index","lab_attempts_map","lab_solutions","lab_status"]:
    if key not in st.session_state:
        # lists for mcqs & labs, maps for attempts; others default
        if key in ["mcqs","labs","lab_list"]:
            st.session_state[key] = []
        elif key == "lab_attempts_map":
            st.session_state[key] = {}
        elif key == "lab_solutions":
            st.session_state[key] = {}
        elif key == "lab_status":
            # status per lab id: "not_started","in_progress","passed","failed","revealed"
            st.session_state[key] = {}
        else:
            st.session_state[key] = 0

# ---------------------------
# HELPER FUNCTIONS
# ---------------------------
def extract_json(text):
    """Try to safely parse JSON block from LLM text."""
    if not text:
        return []
    # attempt direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # find first JSON array or object
    m = re.search(r'(\[.*\]|\{.*\})', text, re.S)
    if not m:
        return []
    sub = m.group(1)
    try:
        return json.loads(sub)
    except Exception:
        try:
            alt = sub.replace("'", '"')
            return json.loads(alt)
        except Exception:
            return []

def llm_chat(prompt, max_tokens=1000):
    """Call OpenAI chat completions and return text (wrap errors)."""
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"user","content":prompt}],
            max_tokens=max_tokens
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"LLM_ERROR: {e}"

def run_user_code_and_tests(user_code_str, testcases_list, function_name, timeout_s=6):
    """
    Run user code in an isolated subprocess using temporary directory.
    Expects testcases_list: list of {"input": <python literal string>, "expected": <python literal string>}
    Returns (all_passed_bool, details_list OR error_dict)
    """
    tmpdir = tempfile.mkdtemp()
    try:
        user_file = os.path.join(tmpdir, "user_code.py")
        # ensure user code defines the required function name; we won't enforce, but the runner will import and call required function
        with open(user_file, "w", encoding="utf-8") as f:
            f.write(user_code_str + "\n")

        runner_file = os.path.join(tmpdir, "run_tests.py")
        with open(runner_file, "w", encoding="utf-8") as f:
            f.write("import json\n")
            # import function by name
            f.write(f"from user_code import {function_name}\n")
            f.write(f"cases = {json.dumps(testcases_list)}\n")
            f.write("out = []\n")
            f.write("for c in cases:\n")
            f.write("    try:\n")
            f.write("        inp = eval(c['input'])\n")
            f.write("    except Exception:\n")
            f.write("        inp = c['input']\n")
            f.write("    try:\n")
            f.write(f"        got = {function_name}(inp)\n")
            f.write("        expected = eval(c['expected']) if isinstance(c['expected'], str) else c['expected']\n")
            f.write("        ok = (got == expected)\n")
            f.write("        out.append({'input':c['input'],'expected':c['expected'],'got': got, 'passed': ok})\n")
            f.write("    except Exception as e:\n")
            f.write("        out.append({'input':c['input'],'expected':c['expected'],'got': None, 'passed': False, 'error': str(e)})\n")
            f.write("print(json.dumps(out))\n")

        proc = subprocess.run([sys.executable, runner_file], cwd=tmpdir, capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode != 0:
            # runtime error - capture stderr
            return False, {"error": proc.stderr or proc.stdout}
        parsed = json.loads(proc.stdout.strip())
        all_passed = all(item.get("passed", False) for item in parsed)
        return all_passed, parsed

    except subprocess.TimeoutExpired:
        return False, {"error": "Execution timed out"}
    except Exception as e:
        return False, {"error": str(e)}
    finally:
        try:
            shutil.rmtree(tmpdir)
        except Exception:
            pass

# ---------------------------
# SHORT TOPIC EXPLANATION
# ---------------------------
st.markdown("<div class='section-box'>", unsafe_allow_html=True)
st.subheader(f"Topic — {choice}")
if st.button("🔎 Generate Short Topic Explanation"):
    with st.spinner("Generating short explanation..."):
        prompt = f"Write a concise explanation for '{choice}' in 3-5 short paragraphs with one real-life example and 1-3 line code snippet."
        text = llm_chat(prompt, max_tokens=600)
        if text.startswith("LLM_ERROR"):
            st.error("Failed to generate explanation.")
            st.error(text)
        else:
            st.session_state.topic_explanation = text

if st.session_state.topic_explanation:
    st.write(st.session_state.topic_explanation)
st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------
# DEEP EXPLANATION + TTS
# ---------------------------
st.markdown("<div class='section-box'>", unsafe_allow_html=True)
st.subheader("Deep Explanation with Real-Life Examples")
if st.button("🎙 Generate Deep Explanation"):
    with st.spinner("Generating deep explanation..."):
        prompt = f"Explain '{choice}' in depth with real-life scenarios, practical examples, mini code snippets, conversational style."
        text = llm_chat(prompt, max_tokens=1200)
        if text.startswith("LLM_ERROR"):
            st.error("Failed to generate deep explanation.")
            st.error(text)
        else:
            st.session_state.deep_explanation = text

if st.session_state.deep_explanation:
    st.write(st.session_state.deep_explanation)
    if st.button("🔊 Listen as AI Teacher"):
        try:
            tts_resp = client.audio.speech.create(model="gpt-4o-mini-tts", voice="alloy", speed=0.8, input=st.session_state.deep_explanation)
            audio_bytes = tts_resp.read()
            st.audio(audio_bytes, format="audio/mp3")
        except Exception:
            st.error("TTS generation failed or is unavailable.")
st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------
# MCQ GENERATOR (5 MCQs, 2 attempts, progress)
# ---------------------------
st.markdown("<div class='section-box'>", unsafe_allow_html=True)
st.subheader("MCQ Quiz (2 Attempts per Question)")

if st.button("Generate 5 MCQs for Topic"):
    with st.spinner("Generating MCQs..."):
        prompt = f"Create 5 MCQs for '{choice}' with options A-D, one correct answer, and one-line explanation. Return JSON array with keys: id, q, options, answer, explain."
        text = llm_chat(prompt, max_tokens=1000)
        arr = extract_json(text)
        # Normalize: if options are dict keep; else attempt to map
        normalized = []
        for item in arr:
            try:
                if not all(k in item for k in ("id","q","options","answer","explain")):
                    continue
                # if options is list -> map to A-D
                opts = item["options"]
                if isinstance(opts, list):
                    opts = {"A": opts[0], "B": opts[1], "C": opts[2], "D": opts[3]}
                normalized.append({"id": item["id"], "q": item["q"], "options": opts, "answer": item["answer"], "explain": item["explain"]})
            except Exception:
                continue
        st.session_state.mcqs = normalized
        st.session_state.mcq_attempts = [0]*len(st.session_state.mcqs)
        st.session_state.mcq_index = 0

if st.session_state.mcqs and st.session_state.mcq_index < len(st.session_state.mcqs):
    mcq = st.session_state.mcqs[st.session_state.mcq_index]
    st.markdown(f"**Q{st.session_state.mcq_index+1}. {mcq['q']}**")
    # Present options in stable order A-D
    opts_display = [f"{k}. {v}" for k,v in mcq['options'].items()]
    ans = st.radio("Select answer:", opts_display, key=f"mcq_{st.session_state.mcq_index}")
    if st.button("Submit Answer"):
        st.session_state.mcq_attempts[st.session_state.mcq_index] += 1
        # derive selected letter
        selected_letter = ans.split(".",1)[0].strip()
        if selected_letter == mcq['answer'] or st.session_state.mcq_attempts[st.session_state.mcq_index] >= 2:
            st.info(f"Correct Answer: {mcq['answer']}\nExplanation: {mcq['explain']}")
            st.session_state.mcq_index += 1
        else:
            st.warning("Incorrect! Try again.")
    st.progress((st.session_state.mcq_index) / max(1, len(st.session_state.mcqs)))
elif st.session_state.mcqs and st.session_state.mcq_index >= len(st.session_state.mcqs):
    st.success("🎉 All MCQs Completed!")
    st.progress(1.0)
st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------
# NEW LAB MODULE (REPLACES OLD LAB SECTION)
# ---------------------------
st.markdown("<div class='section-box'>", unsafe_allow_html=True)
st.subheader("🧪 Auto-Generated Coding Labs (3 Labs)")

# -- Button to generate 3 labs --
if st.button("Generate 3 Labs for Topic"):
    with st.spinner("Requesting 3 labs from LLM..."):
        prompt = (
            f"Create 3 coding lab tasks for topic: '{choice}'.\n"
            "Return a JSON array of 3 objects. Each object must have keys:\n"
            "  id: short id (no spaces),\n"
            "  title: short title,\n"
            "  story: a brief user story (1-3 short paragraphs),\n"
            "  task: the task description (what function to implement),\n"
            "  function_name: the exact function name to implement (e.g., solve_problem),\n"
            "  tests: an array of exactly 3 test objects with keys 'input' and 'expected' where values are python literals as strings (e.g. \"[1,2,3]\", \"6\"),\n"
            "  solution: the correct python function implementation as a string (only the function code)\n"
            "Output must be valid JSON only (array of 3 objects). No extra commentary."
        )
        text = llm_chat(prompt, max_tokens=1400)
        arr = extract_json(text)
        validated = []
        for i, it in enumerate(arr if isinstance(arr, list) else []):
            if all(k in it for k in ("id","title","story","task","function_name","tests","solution")):
                # Ensure tests are strings for input/expected
                tests = it["tests"][:3]
                # Basic normalization: make sure each test has input & expected as strings
                norm_tests = []
                for t in tests:
                    inp = t.get("input")
                    exp = t.get("expected")
                    # convert to JSON string form if not already string
                    if not isinstance(inp, str):
                        inp = json.dumps(inp)
                    if not isinstance(exp, str):
                        exp = json.dumps(exp)
                    norm_tests.append({"input": inp, "expected": exp})
                validated.append({
                    "id": it["id"],
                    "title": it["title"],
                    "story": it["story"],
                    "task": it["task"],
                    "function_name": it["function_name"],
                    "tests": norm_tests,
                    "solution": it["solution"]
                })
        if not validated:
            st.error("Failed to parse labs from LLM. Raw response shown for debugging.")
            st.code(text)
        else:
            st.session_state.lab_list = validated
            st.session_state.lab_index = 0
            st.session_state.lab_attempts_map = {lab["id"]: 0 for lab in validated}
            st.session_state.lab_solutions = {lab["id"]: lab["solution"] for lab in validated}
            st.session_state.lab_status = {lab["id"]:"not_started" for lab in validated}
            st.success(f"Generated {len(validated)} labs.")

# If labs exist, show progress and active lab
if st.session_state.lab_list:
    total_labs = len(st.session_state.lab_list)
    active_index = st.session_state.lab_index
    st.write(f"Lab {active_index+1} of {total_labs}")
    st.progress(active_index / max(1, total_labs))

    # display one lab at a time
    if active_index < total_labs:
        lab = st.session_state.lab_list[active_index]
        st.markdown(f"### {lab['title']}")
        st.markdown("**User story:**")
        st.write(lab["story"])
        st.markdown("**Task:**")
        st.write(lab["task"])
        st.markdown(f"**Implement function:** `{lab['function_name']}`")

        # prepare template code if not exists in session state (create key before widget)
        code_key = f"code_{lab['id']}"
        if code_key not in st.session_state:
            default = textwrap.dedent(f"""
            def {lab['function_name']}(x):
                \"\"\"Implement according to the task.\"\"\" 
                # Your code here
                return None
            """)
            st.session_state[code_key] = default

        # Show text area (widget will manage value in session_state automatically)
        user_code = st.text_area("Write your code here:", value=st.session_state[code_key], height=260, key=code_key)
        # NOTE: DO NOT assign st.session_state[code_key] = user_code AFTER widget creation (Streamlit widget key conflict).
        # The text_area already writes its value into st.session_state[code_key].

        # Run tests button
        if st.button("Run Lab Tests"):
            st.session_state.lab_attempts_map[lab["id"]] += 1
            # syntax check
            try:
                ast.parse(st.session_state[code_key])
            except SyntaxError as se:
                st.error("❌ Syntax Error:")
                st.code(str(se))
            else:
                all_passed, details_or_error = run_user_code_and_tests(st.session_state[code_key], lab["tests"], lab["function_name"])
                if isinstance(details_or_error, dict) and details_or_error.get("error"):
                    st.error("Execution error:")
                    st.code(details_or_error["error"])
                else:
                    details = details_or_error
                    # show results, highlight failing tests in amber
                    any_failed = False
                    for idx, res in enumerate(details, start=1):
                        if res.get("passed"):
                            st.markdown(f"- ✅ Test {idx} — Input: `{res['input']}` → Output: `{res['got']}` (expected `{res['expected']}`)")
                        else:
                            any_failed = True
                            st.markdown(
                                f"<div style='background:#fef3c7;padding:10px;border-radius:6px;margin:6px 0;'>"
                                f"🔴 Test {idx} FAILED — Input: <code>{res['input']}</code><br>"
                                f"Expected: <code>{res['expected']}</code><br>"
                                f"Got: <code>{res.get('got')}</code><br>"
                                f"Error: <code>{res.get('error','')}</code>"
                                f"</div>",
                                unsafe_allow_html=True
                            )

                    # attempt handling
                    attempts = st.session_state.lab_attempts_map[lab["id"]]
                    if not any_failed:
                        st.success("🎉 All tests passed for this lab!")
                        st.session_state.lab_status[lab["id"]] = "passed"
                        # move to next lab after a short pause
                        time.sleep(0.6)
                        st.session_state.lab_index += 1
                        st.experimental_rerun()
                    else:
                        if attempts < 2:
                            st.warning(f"Some tests failed. Attempts left: {2 - attempts}")
                            st.session_state.lab_status[lab["id"]] = "in_progress"
                        else:
                            st.error("Maximum attempts reached for this lab. Revealing correct solution below.")
                            st.session_state.lab_status[lab["id"]] = "revealed"
                            # show solution
                            sol = st.session_state.lab_solutions.get(lab["id"], "Solution not available.")
                            st.markdown("**Correct solution (as provided by LLM):**")
                            st.code(sol)
                            # offer move to next lab
                            if st.button("Continue to next lab"):
                                st.session_state.lab_index += 1
                                st.experimental_rerun()
    else:
        st.success("🎉 You completed all labs!")
        st.progress(1.0)
        # summary of statuses
        st.markdown("### Lab Summary")
        for lab in st.session_state.lab_list:
            st.write(f"- {lab['title']}: {st.session_state.lab_status.get(lab['id'],'not_started')}")
        # reset option
        if st.button("🔁 Reset Labs"):
            st.session_state.lab_list = []
            st.session_state.lab_index = 0
            st.session_state.lab_attempts_map = {}
            st.session_state.lab_solutions = {}
            st.session_state.lab_status = {}
            st.experimental_rerun()
else:
    st.info("Click **Generate 3 Labs for Topic** to create labs for this topic.")

st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------
# Footer Notes
# ---------------------------
st.markdown("<div class='section-box'>", unsafe_allow_html=True)
st.markdown("### Tips & Notes")
st.markdown("""
- MCQs & Labs are generated dynamically by OpenAI.  
- Each MCQ allows 2 attempts; the second wrong attempt shows the correct answer.  
- Labs include 3 test cases each; work one lab at a time in the editor.  
- Each lab allows 2 attempts; after 2 failed attempts the LLM-provided solution is revealed.  
- **Security Warning:** The app runs user code using Python's subprocess mechanism. Do NOT deploy to an untrusted public server without proper sandboxing and safety controls.  
- TTS may depend on your OpenAI plan and SDK support.
""")
st.markdown("</div>", unsafe_allow_html=True)
