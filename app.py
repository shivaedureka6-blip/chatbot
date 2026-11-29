import streamlit as st
from groq import Groq
from dotenv import load_dotenv
import os
import time


# =====================================================
# 1. APPLICATION CONFIGURATION
# =====================================================

load_dotenv()

st.set_page_config(
    page_title="Python AI Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. SYSTEM PROMPT - PROMPT ENGINEERING
# =====================================================

SYSTEM_PROMPT = """
You are an experienced Python Instructor.

Explain Python concepts to beginners
who have never programmed before.

Instructions:

1. Use simple language.
2. Include one real-world analogy.
3. Provide a small Python code example.
4. Explain the code line by line.
5. Keep the explanation under 200 words.

Only answer questions related to Python.

Ignore irrelevant questions and respond that
you are instructed to answer Python-related
queries only.
"""


# =====================================================
# 3. GROQ CLIENT INITIALIZATION
# =====================================================

@st.cache_resource
def get_groq_client():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. "
            "Please configure your .env file."
        )

    return Groq(api_key=api_key)


# =====================================================
# 4. APPLICATION SESSION STATE
# =====================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "statistics" not in st.session_state:
    st.session_state.statistics = None


# =====================================================
# 5. SIDEBAR CONFIGURATION
# =====================================================

with st.sidebar:

    st.title("⚙️ Configuration")

    st.markdown("---")

    model_name = os.getenv("MODEL")

    st.subheader("🤖 LLM Configuration")

    st.write("**Provider:** Groq")

    st.write(
        f"**Model:** {model_name if model_name else 'Not configured'}"
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1
    )

    max_tokens = st.select_slider(
        "Maximum Response Tokens",
        options=[100, 200, 300, 500, 1000, 2000],
        value=500
    )

    st.markdown("---")

    st.subheader("📊 Chat Statistics")

    st.write(
        f"**Total Messages:** {len(st.session_state.messages)}"
    )

    if st.session_state.statistics:

        stats = st.session_state.statistics

        st.metric(
            "Prompt Tokens",
            stats["prompt_tokens"]
        )

        st.metric(
            "Completion Tokens",
            stats["completion_tokens"]
        )

        st.metric(
            "Total Tokens",
            stats["total_tokens"]
        )

        st.metric(
            "Response Time",
            f'{stats["response_time"]} sec'
        )

    st.markdown("---")

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.session_state.statistics = None

        st.rerun()

    st.caption("Powered by Python + Groq + Streamlit")


# =====================================================
# 6. MAIN APPLICATION UI
# =====================================================

st.title("🤖 Python AI Chatbot")

st.markdown(
    """
    Welcome to your AI-powered Python learning assistant!

    Ask questions about Python programming, functions,
    OOP, decorators, exception handling, and more.
    """
)

st.markdown("---")


# =====================================================
# 7. DISPLAY CHAT HISTORY
# =====================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and "metrics" in message:

            with st.expander("📊 Response Statistics"):

                metrics = message["metrics"]

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Prompt Tokens",
                    metrics["prompt_tokens"]
                )

                col2.metric(
                    "Completion Tokens",
                    metrics["completion_tokens"]
                )

                col3.metric(
                    "Total Tokens",
                    metrics["total_tokens"]
                )

                col4.metric(
                    "Response Time",
                    f'{metrics["response_time"]} sec'
                )


# =====================================================
# 8. USER INPUT
# =====================================================

user_prompt = st.chat_input(
    "Ask me anything about Python..."
)


# =====================================================
# 9. GROQ LLM RESPONSE GENERATION
# =====================================================

if user_prompt:

    # Display user message

    with st.chat_message("user"):

        st.markdown(user_prompt)

    # Save user message

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_prompt
        }
    )

    try:

        client = get_groq_client()

        model_name = os.getenv("MODEL")

        if not model_name:
            raise ValueError(
                "MODEL is missing in the .env file."
            )

        # Prepare conversation messages

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]

        messages.extend(
            st.session_state.messages
        )

        # Start response timer

        start_time = time.time()

        # Generate LLM response

        with st.chat_message("assistant"):

            with st.spinner("🤖 AI is thinking..."):

                response = client.chat.completions.create(

                    model=model_name,

                    messages=messages,

                    max_tokens=max_tokens,

                    temperature=temperature
                )

                ai_response = (
                    response.choices[0].message.content
                )

            st.markdown(ai_response)

        # Calculate response time

        stop_time = time.time()

        response_time = round(
            stop_time - start_time,
            2
        )

        # Extract token statistics

        usage = response.usage

        statistics = {

            "prompt_tokens": usage.prompt_tokens,

            "completion_tokens": usage.completion_tokens,

            "total_tokens": usage.total_tokens,

            "response_time": response_time,

            "model": response.model,

            "finish_reason": response.choices[0].finish_reason
        }

        # Save assistant response

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": ai_response,
                "metrics": statistics
            }
        )

        # Update statistics

        st.session_state.statistics = statistics

        # Display response metrics

        with st.expander("📊 Response Statistics", expanded=True):

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Prompt Tokens",
                statistics["prompt_tokens"]
            )

            col2.metric(
                "Completion Tokens",
                statistics["completion_tokens"]
            )

            col3.metric(
                "Total Tokens",
                statistics["total_tokens"]
            )

            col4.metric(
                "Response Time",
                f'{statistics["response_time"]} sec'
            )

            st.write(
                "**Model Used:**",
                statistics["model"]
            )

            st.write(
                "**Finish Reason:**",
                statistics["finish_reason"]
            )

    except Exception as e:

        st.error(
            f"Something went wrong: {str(e)}"
        )