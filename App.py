import streamlit as st
import numpy as np
import json
import hashlib
import os
from PIL import Image

from Description import glcm_rgb, haralick_rgb, bit_rgb, concatenation_rgb
from Distances import manhattan, euclidienne, chebyshev, canbera, recherche_image_similaire


# ====================== AUTHENTIFICATION ======================

def authentification():
    if not os.path.exists('auth.json'):
        with open('auth.json', 'w') as f:
            json.dump({"users": []}, f)
    with open('auth.json') as f:
        return json.load(f)['users']

def enregistrement(users):
    with open('auth.json', 'w') as f:
        json.dump({"users": users}, f)

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def inscription():
    st.title("Inscription")
    with st.form("register_form"):
        username = st.text_input("Nom d'utilisateur")
        password = st.text_input("Mot de passe", type="password")
        confirm = st.text_input("Confirmer le mot de passe", type="password")
        submitted = st.form_submit_button("S'inscrire")

        if submitted:
            if not username or not password:
                st.error("Tous les champs sont requis.")
            elif password != confirm:
                st.error("Les mots de passe ne correspondent pas.")
            else:
                users = authentification()
                if any(u['username'] == username for u in users):
                    st.error("Nom d'utilisateur déjà utilisé.")
                else:
                    users.append({"username": username, "password_hash": hash_password(password)})
                    enregistrement(users)
                    st.success("Inscription réussie. Connectez-vous.")
                    st.session_state.current_page = "login"

def login_page():
    st.title("Connexion")
    users = authentification()
    with st.form("login_form"):
        username = st.text_input("Nom d'utilisateur")
        password = st.text_input("Mot de passe", type="password")
        submitted = st.form_submit_button("Se connecter")

        if submitted:
            user = next((u for u in users if u['username'] == username), None)
            if user and user['password_hash'] == hash_password(password):
                st.session_state.authenticated = True
                st.session_state.current_user = user
                st.session_state.current_page = "app"
                st.rerun()
            else:
                st.error("Identifiants incorrects.")
    
    if st.button("Pas encore de compte ? S'inscrire"):
        st.session_state.current_page = "register"

# ========================= CBIR APP ===========================

def main_app():
    st.title(f" CBIR - Bienvenue {st.session_state.current_user['username']}")

    with st.sidebar:
        st.header("Paramètres")
        if st.button("Se déconnecter"):
            st.session_state.authenticated = False
            st.session_state.current_user = None
            st.session_state.current_page = "login"
            st.rerun()

        # Choix des descripteurs et distances
        descripteur_name = st.selectbox("Descripteur", ["GLCM_RGB", "Haralick_RGB", "BiT_RGB", "Concat_RGB"])
        distance_name = st.selectbox("Distance", ["euclidienne", "manhattan", "chebyshev", "canberra"])
        k = st.slider("Nombre de résultats", min_value=1, max_value=10, value=5)

    # Chargement de l'image requête
    uploaded_file = st.file_uploader("Téléversez une image", type=["jpg", "jpeg", "png", "bmp"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Image requête", use_column_width=True)
        bytes_data = uploaded_file.getvalue()

        if st.button("Rechercher"):
            with st.spinner("Recherche en cours..."):
                temp_path = "temp_image.jpg"
                with open(temp_path, "wb") as f:
                    f.write(bytes_data)

                # Mappage des descripteurs et distances
                descripteur_map = {
                    "GLCM_RGB": glcm_rgb,
                    "Haralick_RGB": haralick_rgb,
                    "BiT_RGB": bit_rgb,
                    "Concat_RGB": concatenation_rgb
                }

                distance_map = {
                    "euclidienne": euclidienne,
                    "manhattan": manhattan,
                    "chebyshev": chebyshev,
                    "canberra": canbera
                }

                # Extraction des caractéristiques de la requête
                desc_func = descripteur_map[descripteur_name]
                query_features = desc_func(temp_path)

                # Chargement des signatures
                path_signatures = f"data/Signatures_{descripteur_name.lower()}.npy"
                if not os.path.exists(path_signatures):
                    st.error("Fichier de signatures introuvable.")
                    return

                signatures = np.load(path_signatures, allow_pickle=True)

                # Recherche
                results = recherche_image_similaire(signatures, query_features, distance_name, k)

                # Affichage
                st.subheader("Résultats :")
                cols = st.columns(k)
                for i, (dist, path, label) in enumerate(results):
                    with cols[i]:
                        st.image(path, caption=f"Classe : {label}\nDistance : {round(dist, 4)}", use_container_width=True)

# ===================== ROUTEUR PRINCIPAL ======================

if 'current_page' not in st.session_state:
    st.session_state.current_page = "login"

if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False

if st.session_state.current_page == "register":
    enregistrement()
elif st.session_state.current_page == "login":
    login_page()
elif st.session_state.current_page == "app" and st.session_state.authenticated:
    main_app()
else:
    st.session_state.current_page = "login"
    st.rerun()
