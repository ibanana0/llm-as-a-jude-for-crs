"""Minimalist manual input form."""

import streamlit as st

from utils.translate_manual_to_metadata import translate_manual_to_metadata


def render_manual_input_form() -> tuple[str, str, str]:
    """Render clean manual input fields without placeholders."""
    col1, col2 = st.columns(2)
    with col1:
        user_demo = st.text_input("User Demographics")
        user_prefs = st.text_area("User Music Preferences", height=90)
    with col2:
        track_title = st.text_input("Track Title")
        track_artist = st.text_input("Artist")
        track_genres = st.text_input("Genres")
        track_attrs = st.text_input("Musical Attributes / Mood")

    dialogue_log = st.text_area("Dialogue History", height=110)

    user_profile, dialogue_context = translate_manual_to_metadata(
        user_age_or_demo=user_demo,
        user_preferences=user_prefs,
        dialogue_log=dialogue_log,
        track_title=track_title,
        track_artist=track_artist,
        track_genres=track_genres,
        track_attributes=track_attrs,
    )
    return user_profile, dialogue_context, ""
