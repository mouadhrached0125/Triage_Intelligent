
import streamlit as st
import pandas as pd
import joblib
import os
import time

from pathlib import Path
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from google.genai import errors


# =====================================================
# 1. CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="NEXUS AI | Smart Support",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "tickets_clean.csv"


# =====================================================
# 2. PREMIUM DESIGN SYSTEM
# =====================================================

st.markdown("""
<style>

/* NEXUS AI — FRESH TEAL / SAGE DESIGN */
:root {
    --ink: #183536;
    --muted: #657B79;
    --teal: #167C73;
    --teal-dark: #105B56;
    --mint: #E5F4EF;
    --line: #DCEAE5;
    --surface: #FFFFFF;
}

.stApp {
    background: #F4F8F6;
    color: var(--ink);
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

.block-container {
    padding: 2rem 3rem 3rem 3rem;
    max-width: 1500px;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #123B3A 0%, #17645C 100%);
    border-right: 1px solid rgba(255,255,255,0.10);
}

[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

[data-testid="stSidebar"] * {
    color: #F2FBF8;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.17);
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 10px 12px;
    border-radius: 10px;
    transition: 0.2s;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255,255,255,0.12);
}

/* TYPOGRAPHY */
h1 {
    color: #183B39 !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #244B47 !important;
    font-weight: 700 !important;
}

p, label {
    color: #657B79;
}

/* HERO */
.hero {
    background: linear-gradient(115deg, #164C49 0%, #187D73 58%, #63A995 100%);
    padding: 36px 40px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 12px 32px rgba(22, 91, 82, 0.16);
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 33px;
    margin-bottom: 8px;
}

.hero p {
    color: #E2F4EF;
    font-size: 15px;
    margin-bottom: 0;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.16);
    color: #FFFFFF;
    padding: 6px 13px;
    border-radius: 20px;
    font-size: 12px;
    margin-bottom: 14px;
}

/* KPI CARDS */
[data-testid="stMetric"] {
    background: #FFFFFF;
    padding: 23px;
    border-radius: 17px;
    border: 1px solid #DDEBE6;
    box-shadow: 0 5px 18px rgba(27, 76, 68, 0.045);
}

[data-testid="stMetricLabel"] {
    color: #718783 !important;
    font-size: 13px !important;
}

[data-testid="stMetricValue"] {
    color: #17665E !important;
    font-size: 29px !important;
    font-weight: 800 !important;
}

/* SECTION CARDS */
.section-card {
    background: #FFFFFF;
    padding: 23px;
    border-radius: 17px;
    border: 1px solid #DDEBE6;
    box-shadow: 0 5px 18px rgba(27, 76, 68, 0.04);
    margin-bottom: 16px;
}

.section-label {
    color: #78918B;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 9px;
}

.section-value {
    color: #1D514B;
    font-size: 19px;
    font-weight: 750;
}

/* BUTTONS */
.stButton > button {
    background: linear-gradient(110deg, #167C73, #279B87);
    color: white !important;
    border: none;
    border-radius: 11px;
    padding: 12px 20px;
    font-weight: 700;
    min-height: 45px;
    box-shadow: 0 5px 14px rgba(22,124,115,0.16);
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(110deg, #105F59, #1B8879);
    transform: translateY(-1px);
}

/* INPUTS */
.stTextInput input, .stTextArea textarea {
    background: #FFFFFF !important;
    border: 1px solid #D5E5DF !important;
    border-radius: 10px !important;
    color: #244B47 !important;
}

.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: #279B87 !important;
    box-shadow: 0 0 0 2px rgba(39,155,135,0.12) !important;
}

/* EXPANDERS */
[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #DDEBE6;
    border-radius: 12px;
    margin-bottom: 10px;
}

/* TABLES */
[data-testid="stDataFrame"] {
    border: 1px solid #DDEBE6;
    border-radius: 12px;
    overflow: hidden;
}

/* DIVIDER */
hr {
    border-color: #DFEBE6;
    margin: 25px 0;
}

/* STATUS BADGES */
.badge {
    display: inline-block;
    padding: 7px 13px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 12px;
}

.priority-high {
    background: #FCE8E5;
    color: #B84B40;
}

.priority-medium {
    background: #FFF1D8;
    color: #986512;
}

.priority-low {
    background: #DFF3E9;
    color: #187653;
}

/* GEMINI RESPONSE */
.ai-response {
    background: linear-gradient(135deg, #EAF7F2, #F5FBF8);
    border: 1px solid #CFE8DD;
    border-left: 5px solid #279B87;
    border-radius: 14px;
    padding: 24px;
    color: #244B47;
    line-height: 1.8;
    white-space: pre-wrap;
}

/* FOOTER */
.footer {
    text-align: center;
    color: #8AA09A;
    font-size: 12px;
    padding: 25px 0 5px 0;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD MODELS, DATA AND GEMINI
# =====================================================

@st.cache_resource
def load_resources():

    priority_model = joblib.load(
        MODELS_DIR / "priority_tfidf_logreg.joblib"
    )

    type_model = joblib.load(
        MODELS_DIR / "best_type_model.joblib"
    )

    queue_model = joblib.load(
        MODELS_DIR / "best_queue_model_tuned.joblib"
    )

    df = pd.read_csv(DATA_PATH)

    rag_df = df[["text", "answer"]].dropna().copy()

    rag_df["text"] = rag_df["text"].astype(str)
    rag_df["answer"] = rag_df["answer"].astype(str)

    rag_df = rag_df[
        (rag_df["text"].str.strip() != "") &
        (rag_df["answer"].str.strip() != "")
    ]

    rag_df = rag_df.drop_duplicates(
        subset=["text", "answer"]
    ).reset_index(drop=True)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=30000,
        ngram_range=(1, 2),
        min_df=2
    )

    ticket_vectors = vectorizer.fit_transform(rag_df["text"])

    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY introuvable dans le fichier .env"
        )

    client = genai.Client(api_key=api_key)

    return (
        priority_model,
        type_model,
        queue_model,
        df,
        rag_df,
        vectorizer,
        ticket_vectors,
        client
    )


# =====================================================
# 4. RAG RETRIEVAL
# =====================================================

def retrieve_similar_tickets(
    query,
    rag_df,
    vectorizer,
    ticket_vectors,
    top_k=3
):

    query_vector = vectorizer.transform([query])

    similarities = cosine_similarity(
        query_vector,
        ticket_vectors
    ).flatten()

    top_indices = similarities.argsort()[-top_k:][::-1]

    results = []

    for index in top_indices:
        results.append({
            "ticket": rag_df.iloc[index]["text"],
            "answer": rag_df.iloc[index]["answer"],
            "similarity": float(similarities[index])
        })

    return results


def build_rag_context(retrieved_tickets):

    context = ""

    for i, item in enumerate(retrieved_tickets, start=1):

        context += f"""
Historical Ticket {i}:
{item["ticket"]}

Historical Response {i}:
{item["answer"]}

Similarity Score: {item["similarity"]:.3f}

-------------------------
"""

    return context


# =====================================================
# 5. GEMINI GENERATION
# =====================================================

def generate_with_retry(client, prompt, max_retries=2):

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt
            )

            if response.text:
                return response.text.strip()

            raise ValueError("Gemini returned an empty response.")

        except errors.APIError as e:
            if e.code in [429, 500, 502, 503, 504]:
                if attempt < max_retries - 1:
                    wait_time = 5 * (2 ** attempt)
                    time.sleep(wait_time)
                else:
                    return (
                        "Gemini AI is temporarily unavailable. "
                        "The ticket classification and similar-ticket "
                        "retrieval were completed successfully. "
                        "Please retry response generation later."
                    )
            else:
                raise

# =====================================================
# 6. SESSION STATE
# =====================================================

if "ticket_history" not in st.session_state:
    st.session_state.ticket_history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None
def go_to_new_ticket():
    st.session_state.page_navigation = "New Ticket"
    st.session_state.last_result = None


# =====================================================
# 7. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <div style="padding: 5px 0 18px 0;">
        <div style="font-size:29px;font-weight:850;color:#FFFFFF;">
            ✦ NEXUS<span style="color:#A99AFF;">AI</span>
        </div>
        <div style="font-size:11px;color:#BDB5E8;letter-spacing:2px;">
            INTELLIGENT SUPPORT
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown(
        "<p style='font-size:11px;color:#A99CCF;letter-spacing:1.5px;'>WORKSPACE</p>",
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Dataset Analytics",
            "New Ticket",
            "Ticket History",
            "About Project"
        ],
        label_visibility="collapsed",
        key="page_navigation"
    )

    st.divider()

    st.markdown("""
    <div style="
        background:rgba(255,255,255,0.08);
        border:1px solid rgba(255,255,255,0.10);
        border-radius:12px;
        padding:14px;">
        <div style="font-size:12px;color:#C6BDF0;font-weight:700;">
            AI SYSTEM STATUS
        </div>
        <div style="font-size:13px;color:#FFFFFF;margin-top:8px;">
            ● ML Classification
        </div>
        <div style="font-size:13px;color:#FFFFFF;margin-top:5px;">
            ● RAG Retrieval
        </div>
        <div style="font-size:13px;color:#FFFFFF;margin-top:5px;">
            ● Gemini Generation
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        "<div style='padding-top:30px;color:#A99FCB;font-size:11px;'>NEXUS AI · DATA SCIENCE PROJECT</div>",
        unsafe_allow_html=True
    )


# =====================================================
# 8. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">✦ AI-POWERED SUPPORT PLATFORM</div>
        <h1>Welcome to NEXUS AI</h1>
        <p>Intelligent ticket classification, semantic retrieval and AI-assisted customer support.</p>
    </div>
    """, unsafe_allow_html=True)

    history = st.session_state.ticket_history

    total = len(history)

    high_count = sum(
        1 for item in history
        if item["priority"].lower() == "high"
    )

    medium_count = sum(
        1 for item in history
        if item["priority"].lower() == "medium"
    )

    low_count = sum(
        1 for item in history
        if item["priority"].lower() == "low"
    )

    st.markdown("### Overview")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Total Tickets", total)

    with c2:
        st.metric("High Priority", high_count)

    with c3:
        st.metric("Medium Priority", medium_count)

    with c4:
        st.metric("Low Priority", low_count)

    st.divider()

    left, right = st.columns([1.2, 1])

    with left:

        st.markdown("### Platform Architecture")

        st.markdown("""
        <div class="section-card">
            <div class="section-label">01 · MACHINE LEARNING</div>
            <div class="section-value">Intelligent Classification</div>
            <p>Automatic prediction of ticket priority, type and responsible support team.</p>
            <span class="badge" style="background:#EEEAFE;color:#6650B8;">3 ML Models</span>
        </div>

        <div class="section-card">
            <div class="section-label">02 · RETRIEVAL AUGMENTED GENERATION</div>
            <div class="section-value">Historical Knowledge Retrieval</div>
            <p>Find the most relevant historical tickets and their corresponding responses.</p>
            <span class="badge" style="background:#DFF7F2;color:#168B78;">TF-IDF + Cosine Similarity</span>
        </div>

        <div class="section-card">
            <div class="section-label">03 · GENERATIVE AI</div>
            <div class="section-value">AI Response Assistant</div>
            <p>Generate contextual and professional customer support responses.</p>
            <span class="badge" style="background:#FFF0E3;color:#C47A32;">Gemini AI</span>
        </div>
        """, unsafe_allow_html=True)

    with right:

        st.markdown("### Recent Activity")

        if history:

            recent_df = pd.DataFrame(history[:5])

            st.dataframe(
                recent_df[
                    ["subject", "priority", "type", "queue"]
                ],
                width="stretch",
                hide_index=True
            )

        else:

            st.markdown("""
            <div class="section-card" style="text-align:center;padding:45px 20px;">
                <div style="font-size:38px;">✦</div>
                <div class="section-value">No activity yet</div>
                <p>Submit your first ticket to see your activity here.</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### Quick Access")

        st.button(
            "＋ Analyze a New Ticket",
            width="stretch",
            on_click=go_to_new_ticket
        )


# =====================================================
# DATASET ANALYTICS
# =====================================================

elif page == "Dataset Analytics":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">✦ DATA INTELLIGENCE CENTER</div>
        <h1>Dataset Analytics</h1>
        <p>Explore the dataset, understand ticket distributions and analyze support categories.</p>
    </div>
    """, unsafe_allow_html=True)

    try:

        # Load real dataset
        df = pd.read_csv(DATA_PATH)

        # Basic cleaning for display
        total_rows = len(df)
        total_columns = len(df.columns)

        priority_counts = df["priority"].value_counts()
        type_counts = df["type"].value_counts()
        queue_counts = df["queue"].value_counts()

        st.markdown("### Dataset Overview")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric("Total Tickets", f"{total_rows:,}")

        with c2:
            st.metric("Total Features", total_columns)

        with c3:
            st.metric(
                "Ticket Categories",
                df["type"].nunique()
            )

        with c4:
            st.metric(
                "Support Teams",
                df["queue"].nunique()
            )

        st.divider()

        # Priority distribution
        st.markdown("### Priority Distribution")

        c1, c2 = st.columns([1.4, 1])

        with c1:
            priority_chart = priority_counts.rename_axis(
                "Priority"
            ).reset_index(name="Number of Tickets")

            st.bar_chart(
                priority_chart,
                x="Priority",
                y="Number of Tickets",
                color="#7965D8"
            )

        with c2:
            st.markdown("#### Priority Details")

            for label, value in priority_counts.items():

                percentage = value / total_rows * 100

                st.markdown(
                    f"**{label}** — {value:,} tickets ({percentage:.1f}%)"
                )

                st.progress(float(percentage / 100))

        st.divider()

        # Ticket type distribution
        st.markdown("### Ticket Type Distribution")

        c1, c2 = st.columns([1.4, 1])

        with c1:
            type_chart = type_counts.rename_axis(
                "Ticket Type"
            ).reset_index(name="Number of Tickets")

            st.bar_chart(
                type_chart,
                x="Ticket Type",
                y="Number of Tickets",
                color="#20BFA9"
            )

        with c2:
            st.markdown("#### Type Details")

            for label, value in type_counts.items():

                percentage = value / total_rows * 100

                st.markdown(
                    f"**{label}** — {value:,} ({percentage:.1f}%)"
                )

                st.progress(float(percentage / 100))

        st.divider()

        # Queue distribution
        st.markdown("### Support Team Distribution")

        queue_chart = queue_counts.rename_axis(
            "Support Team"
        ).reset_index(name="Number of Tickets")

        st.bar_chart(
            queue_chart,
            x="Support Team",
            y="Number of Tickets",
            color="#E6A45B",
            horizontal=True
        )

        st.divider()

        # Dataset preview
        st.markdown("### Dataset Preview")

        st.caption(
            "A preview of the processed dataset used by the AI models."
        )

        st.dataframe(
            df.head(10),
            width="stretch",
            hide_index=True
        )

        # Download dataset
        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Processed Dataset",
            data=csv_data,
            file_name="tickets_clean.csv",
            mime="text/csv"
        )

    except Exception as e:

        st.error(f"Unable to load dataset analytics: {e}")

# =====================================================
# 9. NEW TICKET
# =====================================================

elif page == "New Ticket":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">✦ SMART TICKET ANALYSIS</div>
        <h1>Submit a New Ticket</h1>
        <p>Describe the customer's issue. NEXUS AI will analyze and assist automatically.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Ticket Information")

    with st.container():

        subject = st.text_input(
            "Ticket Subject",
            placeholder="e.g. Problem with account access"
        )

        description = st.text_area(
            "Issue Description",
            placeholder="Describe the customer's problem in detail...",
            height=170
        )

    analyze_button = st.button(
        "✦ Analyze Ticket",
        type="primary",
        width="stretch"
    )

    if analyze_button:

        if not subject.strip() or not description.strip():

            st.warning("Please complete both ticket fields.")

        else:

            ticket_text = subject.strip() + " " + description.strip()

            try:

                with st.spinner("Initializing AI resources..."):

                    (
                        priority_model,
                        type_model,
                        queue_model,
                        df,
                        rag_df,
                        vectorizer,
                        ticket_vectors,
                        client
                    ) = load_resources()

                with st.spinner("Analyzing ticket with Machine Learning..."):

                    priority = priority_model.predict([ticket_text])[0]
                    ticket_type = type_model.predict([ticket_text])[0]
                    queue = queue_model.predict([ticket_text])[0]

                with st.spinner("Retrieving similar historical tickets..."):

                    retrieved_tickets = retrieve_similar_tickets(
                        ticket_text,
                        rag_df,
                        vectorizer,
                        ticket_vectors,
                        top_k=3
                    )

                context = build_rag_context(retrieved_tickets)

                prompt = f"""
You are an AI assistant for a technical customer support team.

NEW CUSTOMER TICKET:
{ticket_text}

TICKET CLASSIFICATION:
Priority: {priority}
Type: {ticket_type}
Assigned Queue: {queue}

HISTORICAL CONTEXT:
{context}

INSTRUCTIONS:
- Write a professional, clear and empathetic response.
- Use historical responses only as guidance, never copy them directly.
- Focus specifically on the issue described in the NEW CUSTOMER TICKET.
- Do not copy placeholders or template variables from historical responses.
- Never use placeholders such as <name>, <acc_num>, [customer name], or similar.
- If the customer's name is unknown, begin with a neutral greeting such as "Hello,".
- Do not invent the customer's name or any personal information.
- Do not invent technical facts, troubleshooting results or actions.
- Do not claim that a refund, escalation, transfer or resolution has occurred.
- Ask for additional information only when necessary to investigate the issue.
- Never request passwords or full payment card details.
- Do not reproduce personal information from historical tickets.
- Ask customers to share sensitive account information only through a secure support channel.
- Generate the response in English.
- Return only the proposed customer response.
- Do not include headings, explanations or comments about the generated response.

PROPOSED RESPONSE:
"""

                with st.spinner("Gemini is generating the suggested response..."):

                    generated_answer = generate_with_retry(
                        client,
                        prompt
                    )

                result = {
                    "subject": subject,
                    "ticket": ticket_text,
                    "priority": str(priority),
                    "type": str(ticket_type),
                    "queue": str(queue),
                    "retrieved_tickets": retrieved_tickets,
                    "generated_response": generated_answer
                }

                st.session_state.last_result = result

                st.session_state.ticket_history.insert(
                    0,
                    {
                        "subject": subject,
                        "priority": str(priority),
                        "type": str(ticket_type),
                        "queue": str(queue)
                    }
                )

                st.success("Ticket analyzed successfully!")

            except Exception as e:

                st.error(f"Analysis error: {e}")

    # Display previous/current result
    result = st.session_state.last_result

    if result:

        st.divider()

        st.markdown("### Classification Results")

        c1, c2, c3 = st.columns(3)

        with c1:

            priority_class = (
                "priority-high" if result["priority"].lower() == "high"
                else "priority-medium" if result["priority"].lower() == "medium"
                else "priority-low"
            )

            st.markdown(f"""
            <div class="section-card">
                <div class="section-label">PRIORITY LEVEL</div>
                <span class="badge {priority_class}">
                    {result["priority"].upper()}
                </span>
            </div>
            """, unsafe_allow_html=True)

        with c2:

            st.markdown(f"""
            <div class="section-card">
                <div class="section-label">TICKET TYPE</div>
                <div class="section-value">{result["type"]}</div>
            </div>
            """, unsafe_allow_html=True)

        with c3:

            st.markdown(f"""
            <div class="section-card">
                <div class="section-label">ASSIGNED TEAM</div>
                <div class="section-value">{result["queue"]}</div>
            </div>
            """, unsafe_allow_html=True)

        st.divider()

        st.markdown("### Similar Historical Tickets")

        for i, item in enumerate(
            result["retrieved_tickets"],
            start=1
        ):

            with st.expander(
                f"Historical Ticket {i}  ·  Similarity {item['similarity']:.3f}"
            ):

                st.markdown("**Original Ticket**")
                st.write(item["ticket"])

                st.markdown("**Historical Response**")
                st.write(item["answer"])

        st.divider()

        st.markdown("### ✦ AI-Generated Suggested Response")

        st.markdown(
            f'<div class="ai-response">{result["generated_response"]}</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "AI-generated suggestion. Human validation is required before sending."
        )

        

        st.divider()

        st.markdown("### Original Ticket")
        st.write(result["ticket"])


# =====================================================
# 10. TICKET HISTORY
# =====================================================

elif page == "Ticket History":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">✦ ACTIVITY CENTER</div>
        <h1>Ticket History</h1>
        <p>Review the tickets analyzed during your current session.</p>
    </div>
    """, unsafe_allow_html=True)

    history = st.session_state.ticket_history

    if history:

        history_df = pd.DataFrame(history)

        st.metric("Total Analyzed Tickets", len(history))

        st.dataframe(
            history_df,
            width="stretch",
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download History CSV",
            data=csv_data,
            file_name="nexus_ticket_history.csv",
            mime="text/csv"
        )

    else:

        st.info("No tickets have been analyzed yet.")


# =====================================================
# 11. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">✦ PROJECT INFORMATION</div>
        <h1>About NEXUS AI</h1>
        <p>An intelligent platform combining Machine Learning, RAG and Generative AI.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Overview")

    st.markdown("""
    NEXUS AI is an intelligent technical support platform designed
    to automate ticket classification and assist support agents
    in responding to customer requests.
    """)

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="section-card">
            <div class="section-value">Machine Learning</div>
            <p>Three predictive models classify priority, ticket type and responsible support team.</p>
        </div>

        <div class="section-card">
            <div class="section-value">RAG Architecture</div>
            <p>Historical tickets are retrieved using TF-IDF and cosine similarity.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="section-card">
            <div class="section-value">Generative AI</div>
            <p>Gemini uses the retrieved context to propose customer responses.</p>
        </div>

        <div class="section-card">
            <div class="section-value">Human Validation</div>
            <p>Support agents review and validate AI-generated suggestions before use.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Technologies")

    st.markdown("""
    `Python`  `Scikit-learn`  `Pandas`  `TF-IDF`
    `Streamlit`  `Gemini API`  `RAG`
    """)


# =====================================================
# 12. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    NEXUS AI · Intelligent Support Ticket Triage · Data Science Project
</div>
""", unsafe_allow_html=True)
