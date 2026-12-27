# -----------------------------
# Chat input
# -----------------------------
user_input = st.chat_input("Ask about the weather...")

if user_input:

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):

        with st.spinner("Processing your question... 🌍"):

            try:

                # Input guardrail
                validation = guardrail_agent.run_sync(
                    user_input
                ).output

                # Debugging: view guardrail classification
                with st.expander("Guardrail Validation"):

                    st.json(validation.model_dump())

                # Reject unrelated questions
                if not validation.is_allowed:

                    answer = (
                        "I am a weather assistant. "
                        "I can only answer weather-related questions."
                    )

                else:

                    # Call weather agent
                    result = weather_agent.run_sync(
                        user_input
                    )

                    answer = result.output

                # Display response
                st.markdown(answer)

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception:

                error_msg = "Unable to process your request. Please try again."

                st.error(error_msg)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })
