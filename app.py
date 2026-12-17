
import json
from pathlib import Path

import streamlit as st

from guards import guard
from rag import (
    load_data,
    create_chunks,
    embed_chunks,
    build_rag_answer
)
from mock_llm import FALLBACK, REFUSAL


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"


# Build the retrieval system only once.
@st.cache_resource
def load_rag_system():

    articles, questions, guard_tests = load_data()

    with open(
        OUTPUTS / "rag_choice.json",
        "r",
        encoding="utf-8"
    ) as file:

        choice = json.load(file)

    chunks = create_chunks(
        articles,
        choice["strategy"]
    )

    embeddings = embed_chunks(chunks)

    return chunks, embeddings, choice


def main():

    st.set_page_config(
        page_title="Airtel Care Desk",
        page_icon="📞",
        layout="centered"
    )

    st.title("Airtel Customer Care Desk")

    st.write(
        "Ask a question about Airtel services and policies."
    )

    # Initialize history.
    if "history" not in st.session_state:
        st.session_state.history = []

    # Load the RAG system.
    chunks, embeddings, choice = load_rag_system()

    # Customer question input.
    question = st.text_input(
        "Ask the care desk",
        key="question"
    )

    # Ask button.
    if st.button("Ask", key="ask"):

        decision = guard(question)

        if decision != "allow":

            outcome = f"Blocked: {decision}"

            st.warning(outcome)

        else:

            answer = build_rag_answer(
                question,
                chunks,
                embeddings,
                k=choice["k"],
                threshold=choice["threshold"],
                use_system_prompt=True
            )

            outcome = answer

            if answer in [FALLBACK, REFUSAL]:

                st.error(answer)

            else:

                st.success(answer)

        # Save every question and its outcome.
        st.session_state.history.append({
            "question": question,
            "outcome": outcome
        })

    # Display question history in sidebar.
    st.sidebar.title("Question History")

    if not st.session_state.history:

        st.sidebar.write("No questions asked yet.")

    else:

        for item in reversed(st.session_state.history):

            st.sidebar.markdown(
                f"**Question:** {item['question']}"
            )

            st.sidebar.markdown(
                f"**Outcome:** {item['outcome']}"
            )

            st.sidebar.divider()


if __name__ == "__main__":
    main()
