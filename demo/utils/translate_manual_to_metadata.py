"""Translate manual user inputs into Hugging Face TalkPlay metadata format."""


def translate_manual_to_metadata(
    user_age_or_demo: str,
    user_preferences: str,
    dialogue_log: str,
    track_title: str,
    track_artist: str,
    track_genres: str,
    track_attributes: str,
) -> tuple[str, str]:
    """Format manual inputs into (user_profile, dialogue_context) strings for the LLM judge."""
    profile_parts = []
    if user_age_or_demo.strip():
        profile_parts.append(f"Demographics: {user_age_or_demo.strip()}")
    if user_preferences.strip():
        profile_parts.append(f"Music Preferences: {user_preferences.strip()}")
    user_profile = "\n".join(profile_parts) if profile_parts else "No user profile provided."

    track_meta = (
        f"[Recommended Track Metadata]\n"
        f"Title: {track_title.strip() or 'Unknown'}\n"
        f"Artist: {track_artist.strip() or 'Unknown'}\n"
        f"Genres: {track_genres.strip() or 'Unknown'}\n"
        f"Musical Attributes / Mood: {track_attributes.strip() or 'N/A'}"
    )

    dialogue_clean = dialogue_log.strip() or "User: Recommend me a song."
    dialogue_context = f"{dialogue_clean}\n\n{track_meta}"
    return user_profile, dialogue_context
