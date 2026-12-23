import pytest

from src.controles import (
    anomalies_de_forme,
    chiffres_sans_source,
    nettoyer_lettre,
    pratiques_sans_preuve,
    problemes_confirmes,
)

NOM = "Kossi Noumagno"


@pytest.mark.parametrize("fuite", [
    "besoin 0", "besoins 5 et 6", "besoin\u202fid\u202f1", "missions\u202f13‑16", "compétence 11", "soft skills 17",
])
def test_repere_interne_detecte_puis_retire_entre_parentheses(fuite):
    lettre = f"Ce projet répond à vos attentes ({fuite}) et me motive."
    assert anomalies_de_forme(lettre)
    assert "Ce projet répond à vos attentes et me motive." in nettoyer_lettre(lettre, NOM)


def test_repere_interne_dans_la_phrase_reste_signale():
    assert anomalies_de_forme(nettoyer_lettre("Comme le requiert le besoin 18.", NOM))


@pytest.mark.parametrize("phrase", [
    "Une mission 6 mois à Lyon.", "J'ai besoin de 3 jours.", "Deux missions en 2026.",
])
def test_phrases_normales_acceptees(phrase):
    assert anomalies_de_forme(phrase) == []


def test_signature_vide_remplacee():
    lettre = "Cordialement.\n\n[Nom Prénom]  \n[Adresse] – [Téléphone] – [E‑mail]"
    assert nettoyer_lettre(lettre, NOM) == f"Cordialement.\n\n{NOM}"


def test_signature_existante_non_dupliquee():
    assert nettoyer_lettre(f"Cordialement.\n\n{NOM}", NOM).count(NOM) == 1


def test_markdown_retire():
    assert "**" not in nettoyer_lettre("Le projet **VentiRE** est fini.", NOM)


def test_chiffre_invente_detecte():
    assert chiffres_sans_source("une base de plus de 7\u202f000 chunks", "763 chunks") == ["7000"]


def test_chiffres_exacts_acceptes():
    source = "50 000 transactions, précision 0.997, 763 chunks"
    assert chiffres_sans_source("50\u202f000 transactions, 99,7 % de précision, plus de 700 chunks", source) == []


def test_pratique_absente_du_dossier():
    assert pratiques_sans_preuve("Code couvert par des tests unitaires.", "Python, Streamlit") == ["tests unitaires"]
    assert pratiques_sans_preuve("Déploiement Docker.", "Python, Docker") == []


def test_arbitrage_des_alertes_du_verificateur():
    lettre = "J'ai utilisé LightGBM, Azure Blob Storage et Power BI pour le projet RTE."
    dossier = "Projet RTE : LightGBM, Streamlit. Autre projet : Power BI. Données Azure Predictive Maintenance."
    alertes = [
        {"extrait": "x", "terme": "LightGBM", "type": "absent"},              # faux : présent
        {"extrait": "x", "terme": "Azure Blob Storage", "type": "absent"},    # vrai
        {"extrait": "x", "terme": "Power BI", "type": "mauvais_projet"},      # retenu
        {"extrait": "x", "terme": "Kubernetes", "type": "absent"},            # pas dans la lettre
    ]
    assert [p["terme"] for p in problemes_confirmes(alertes, lettre, dossier)] == ["Azure Blob Storage", "Power BI"]
