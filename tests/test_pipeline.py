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
FAITS_OK = {"problemes": []}
FAITS_KO = {"problemes": [{"extrait": "avec Docker", "terme": "Docker", "type": "absent"}]}
LETTRE_KO = "Madame, Monsieur, j'ai déployé ce projet avec Docker."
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
    llm(ANALYSE, MATCHING, LETTRE_KO, FAITS_KO, CRITIQUE_OK, LETTRE_KO, FAITS_KO)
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


def test_requete_toujours_sous_la_limite_groq():
    messages = [{"role": "user", "content": "x" * 20000}]
    reponse = agent._budget_reponse(messages, 3000)
    assert 20000 / agent.CARACTERES_PAR_TOKEN + reponse <= agent.LIMITE_TOKENS_REQUETE
    assert agent._budget_reponse([{"role": "user", "content": "court"}], 3000) == 3000
    with pytest.raises(ValueError):
        agent._budget_reponse([{"role": "user", "content": "x" * 40000}], 3000)


def test_json_invalide_relance_avec_une_autre_temperature(monkeypatch):
    temperatures = []

    def creer(**kwargs):
        temperatures.append(kwargs["temperature"])
        if len(temperatures) == 1:
            raise RuntimeError("json_validate_failed")
        return "ok"

    monkeypatch.setattr(agent.time, "sleep", lambda _: None)
    monkeypatch.setattr(agent, "client", SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=creer))))
    assert agent._appel_groq([{"role": "user", "content": "a"}], "m", 0, 100) == "ok"
    assert temperatures[1] > temperatures[0]
