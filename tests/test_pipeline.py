"""Pipeline complet avec un LLM simulé : aucun appel réseau."""
import json
import os
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

os.environ.setdefault("GROQ_API_KEY", "cle-factice")

import src.agent as agent
from src.historique import jours_sans_lettre

OFFRE = {"title": "Stage Data", "company": "ACME", "description": "Analyser des données."}
ANALYSE = {"besoins": [{"id": 0, "texte": "Analyser des données", "importance": "high"}]}
MATCHING = {
    "correspondances": [{"besoin_id": 0, "niveau_correspondance": "forte", "preuve": "p", "projet": "VentiRE"}],
    "projets_selectionnes": [{"nom": "VentiRE", "besoins_couverts": [0]}],
}
FAITS_OK = {"fidelite_factuelle_ok": True, "score_fidelite": 9}
FAITS_KO = {"fidelite_factuelle_ok": False, "score_fidelite": 3, "faits_non_verifies": ["Docker"]}
CRITIQUE_OK = {"score": 8}
LETTRE_OK = "Madame, Monsieur, voici ma candidature."


@pytest.fixture
def llm(monkeypatch):
    """Rejoue des réponses dans l'ordre et garde les prompts envoyés."""
    def installer(*reponses):
        file, prompts = list(reponses), []

        def faux_appel(messages, **_):
            prompts.append("\n".join(m["content"] for m in messages))
            r = file.pop(0)
            contenu = r if isinstance(r, str) else json.dumps(r)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=contenu))])

        monkeypatch.setattr(agent, "_appel_groq", faux_appel)
        return prompts, file
    return installer


def lancer(cv="Python. Master 2 UHA"):
    return agent.analyser_et_rediger(OFFRE, cv, "Portfolio VentiRE", "GitHub")


def test_lettre_correcte_validee_sans_regeneration(llm):
    prompts, reste = llm(ANALYSE, MATCHING, LETTRE_OK, FAITS_OK, CRITIQUE_OK)
    resultat = lancer()
    assert resultat["score_adequation"] == 100 and reste == []


def test_verificateur_recoit_le_dossier_et_redacteur_aucun_id(llm):
    prompts, _ = llm(ANALYSE, MATCHING, LETTRE_OK, FAITS_OK, CRITIQUE_OK)
    lancer("CV-ORIGINAL")
    assert "CV-ORIGINAL" in prompts[3]
    assert "besoin_id" not in prompts[2] and "besoins_couverts" not in prompts[2]


def test_fuite_provoque_une_regeneration(llm):
    prompts, reste = llm(ANALYSE, MATCHING, "Répond au besoin 0.", FAITS_OK, CRITIQUE_OK,
                         LETTRE_OK, FAITS_OK, CRITIQUE_OK)
    assert "besoin 0" not in lancer()["lettre_motivation"]
    assert "besoin 0" in prompts[5] and reste == []


def test_fait_invente_deux_fois_rejete(llm):
    llm(ANALYSE, MATCHING, LETTRE_OK, FAITS_KO, CRITIQUE_OK, LETTRE_OK, FAITS_KO)
    assert lancer() is None


def test_fuite_persistante_rejetee(llm):
    llm(ANALYSE, MATCHING, "Besoin 0.", FAITS_OK, CRITIQUE_OK, "Besoin 1.", FAITS_OK)
    assert lancer() is None


def test_fin_du_cv_conservee():
    cv = "mot \n \n" * 900 + "FIN-DU-CV"          # 6 300 caractères bruts, 3 600 utiles
    assert agent._extraits_candidat(cv, "", "")["cv"].endswith("FIN-DU-CV")


def test_alerte_absence_de_lettre(tmp_path):
    etat, t0 = str(tmp_path / "etat.json"), datetime(2026, 9, 14)
    assert jours_sans_lettre(1, etat, t0) == 0
    assert jours_sans_lettre(0, etat, t0 + timedelta(days=5)) == 5
    assert jours_sans_lettre(2, etat, t0 + timedelta(days=6)) == 0
