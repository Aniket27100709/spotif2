from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Spotify Song Recommendation", layout="wide")

import numpy as np
import pandas as pd
import streamlit.components.v1 as components


@st.cache_data
def load_data():
    data_path = Path(__file__).resolve().parent / "filtered_track_df.csv"
    if not data_path.is_file():
        st.error(
            f"Dataset not found: {data_path}. Place filtered_track_df.csv next to app2.py "
            "and restart the app."
        )
        st.stop()

    df = pd.read_csv(data_path)
    df["genres"] = df.genres.apply(lambda x: [i[1:-1] for i in str(x)[1:-1].split(", ")])
    return df.explode("genres")


genre_names = ["Dance Pop", "Electronic", "Electropop", "Hip Hop", "Jazz", "K-pop",
               "Latin", "Pop", "Pop Rap", "R&B", "Rock"]
audio_feats = ["acousticness", "danceability", "energy", "instrumentalness", "valence", "tempo"]
TEMPO_MAX = 244.0

exploded_track_df = load_data()


def n_neighbors_uri_audio(genre, start_year, end_year, test_feat):
    genre = genre.lower()
    genre_data = exploded_track_df[
        (exploded_track_df["genres"] == genre)
        & (exploded_track_df["release_year"] >= start_year)
        & (exploded_track_df["release_year"] <= end_year)
    ]
    genre_data = genre_data.sort_values(by="popularity", ascending=False)[:500]

    if genre_data.empty:
        return [], []

    features = genre_data[audio_feats].to_numpy(dtype=float)

    # Scale tempo to 0-1 so it doesn't dominate the distance calculation
    scale = np.array([1, 1, 1, 1, 1, 1 / TEMPO_MAX])
    query = np.array(test_feat, dtype=float) * scale

    # Euclidean distance to every song, closest first (same as NearestNeighbors)
    distances = np.linalg.norm(features * scale - query, axis=1)
    order = np.argsort(distances)

    uris = genre_data.iloc[order]["uri"].tolist()
    audios = features[order]
    return uris, audios


def show_track(track_html, audio):
    components.html(track_html, height=400)
    with st.expander("See more details"):
        chart_df = pd.DataFrame({"value": audio[:5]}, index=audio_feats[:5])
        st.bar_chart(chart_df, height=300)


st.title("Spotify Song Recommendation")

st.write(
    "Welcome, music lovers! This is the place where you can customize what you want "
    "to listen to based on genre and several key audio features. Try playing around "
    "with different settings and listen to the songs recommended by the system!"
)
st.markdown(" ")
st.markdown(" ")
st.image("spot.png")

with st.container():
    col1, _, col3, _ = st.columns((2, 0.5, 0.5, 0.5))
    with col3:
        st.markdown("***Choose your genre:***")
        genre = st.radio(
            "Genre",
            genre_names,
            index=genre_names.index("Pop"),
            label_visibility="collapsed",
        )
    with col1:
        st.markdown("***Choose features to customize:***")
        start_year, end_year = st.slider("Select the year range", 1990, 2019, (2015, 2019))
        acousticness = st.slider("Acousticness", 0.0, 1.0, 0.5)
        danceability = st.slider("Danceability", 0.0, 1.0, 0.5)
        energy = st.slider("Energy", 0.0, 1.0, 0.5)
        instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.0)
        valence = st.slider("Valence", 0.0, 1.0, 0.45)
        tempo = st.slider("Tempo", 0.0, TEMPO_MAX, 118.0)

tracks_per_page = 6
test_feat = [acousticness, danceability, energy, instrumentalness, valence, tempo]
uris, audios = n_neighbors_uri_audio(genre, start_year, end_year, test_feat)

tracks = [
    f'<iframe src="https://open.spotify.com/embed/track/{uri}" width="260" height="380" '
    f'frameborder="0" allowtransparency="true" allow="encrypted-media"></iframe>'
    for uri in uris
]

current_inputs = [genre, start_year, end_year] + test_feat
if st.session_state.get("previous_inputs") != current_inputs:
    st.session_state["start_track_i"] = 0
    st.session_state["previous_inputs"] = current_inputs

if "start_track_i" not in st.session_state:
    st.session_state["start_track_i"] = 0

with st.container():
    col1, _, col3 = st.columns([2, 1, 2])

    if not tracks:
        st.warning("No songs found for these settings. Try a wider year range or a different genre.")
    else:
        if st.button("Recommend More Songs"):
            if st.session_state["start_track_i"] < len(tracks):
                st.session_state["start_track_i"] += tracks_per_page

        start = st.session_state["start_track_i"]
        if start < len(tracks):
            page_tracks = tracks[start:start + tracks_per_page]
            page_audios = audios[start:start + tracks_per_page]
            for i, (track, audio) in enumerate(zip(page_tracks, page_audios)):
                with (col1 if i % 2 == 0 else col3):
                    show_track(track, audio)
        else:
            st.write("No songs left to recommend")
