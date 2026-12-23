"""
Essai réel du pipeline LLM sur une offre FICTIVE : aucune collecte, rien n'est
enregistré. Usage : GROQ_API_KEY=... python scripts/essai_llm.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import src.agent as agent
from src.github_parser import lire_profil_github
from src.parser import lire_portfolio_html

OFFRE = {
    "title": "Data Scientist - prévision de la demande électrique (H/F)",
    "company": "Énergie Exemple (entreprise fictive)",
    "description": (
        "Au sein de l'équipe Données, vous développez des modèles de prévision de la demande "
        "électrique. Missions : préparer et fiabiliser les séries temporelles, comparer des modèles "
        "de gradient boosting et des modèles de fondation, quantifier l'incertitude des prévisions, "
        "construire un tableau de bord pour les équipes métier, documenter les résultats. "
        "Profil : master en data science ou mathématiques appliquées, Python, pandas, "
        "scikit-learn, notions de statistiques. Docker et Azure sont un plus."
    ),
}

_rediger = agent._rediger_lettre


def _rediger_et_afficher(*args, **kwargs):
    lettre = _rediger(*args, **kwargs)
    print(f"----- version rédigée -----\n{lettre}\n---------------------------")
    return lettre


agent._rediger_lettre = _rediger_et_afficher

resultat = agent.analyser_et_rediger(
    offre=OFFRE,
    cv_texte="",
    portfolio_texte=lire_portfolio_html("data/portfolio.html"),
    github_texte=lire_profil_github("Dave-kossi"),
)
if resultat is None:
    print("Résultat : lettre rejetée par le contrôle qualité (le pipeline fonctionne).")
else:
    print(f"Résultat : lettre validée, score {resultat['score_adequation']}/100, "
          f"fidélité {resultat['score_fidelite']}/10, critique {resultat['score_lettre']}/10")
