import json
import os
import random
import re
import time
from datetime import datetime
import pandas as pd

from src.agent import analyser_et_rediger, ErreurTechniqueMatchCraft
from src.company_scraper import MOTS_CLES_PAR_DEFAUT, collecter_offres_grands_groupes
from src.github_parser import lire_profil_github
from src.historique import (
    JOURS_RETENTION_MAX,
    JOURS_SANS_LETTRE_MAX,
    charger_historique,
    jours_sans_lettre,
    purger_historique,
    sauvegarder_historique,
)
from src.parser import lire_cv_pdf, lire_portfolio_html
from src.scraper import collecter_offres

# ==========================================
# CONFIGURATION MATCHCRAFT AI
# ==========================================
GITHUB_USERNAME = "Dave-kossi"
SEUIL_SCORE_MIN = 70
# Quota gratuit Groq : ~200k tokens/jour/modèle, ~20-25k tokens par offre analysée.
# On plafonne donc le nombre de NOUVELLES offres analysées par passage (2 passages/jour).
MAX_OFFRES_PAR_RUN = 8

CHEMIN_CV = "data/cv.pdf"  # facultatif, ignoré par git (données personnelles)
CHEMIN_PORTFOLIO = "data/portfolio.html"
CHEMIN_REJETS = "data/offres_rejetees.json"

# ==========================================
# FILTRES : STAGE OU ALTERNANCE (DATA / IA)
# ==========================================
MOTS_CLES_DOMAINE = [
    "data science", "data scientist", "data analyst", "data analytics", "analytics",
    "machine learning", "deep learning",
    "intelligence artificielle", "ia", "ai", "ai engineer", "ai engineering",
    "nlp", "computer vision", "llm", "large language model",
    "generative ai", "ia generative", "genai",
    "data engineer", "data engineering",
    "mlops", "ml engineer", "ml engineering",
]

MOTS_CLES_CONTRAT = [
    "stage", "stagiaire", "intern", "internship",
    "alternance", "alternant", "apprentissage", "apprenti",
    "contrat de professionnalisation", "contrat d'apprentissage",
]


def _contient_mot(mots: list, texte: str) -> bool:
    """Matching à limites de mots — évite les faux positifs."""
    return any(re.search(rf"\b{re.escape(mot)}\b", texte) for mot in mots)


def est_stage_data_valide(titre: str, description: str) -> bool:
    """Vérifie que l'offre est un stage/alternance ciblant la Data / IA."""
    texte = f"{titre} {description}".lower()
    est_stage_ou_alternance = _contient_mot(MOTS_CLES_CONTRAT, texte)
    est_domaine_cible = _contient_mot(MOTS_CLES_DOMAINE, texte)
    return est_stage_ou_alternance and est_domaine_cible


# ==========================================
# GESTION DU CACHE DES REJETS
# ==========================================
def charger_ids_rejetes(chemin: str = CHEMIN_REJETS) -> set:
    if not os.path.exists(chemin):
        return set()
    try:
        with open(chemin, "r", encoding="utf-8") as f:
            return set(json.load(f))
    except Exception as e:
        print(f"⚠️ Erreur chargement rejets : {e}")
        return set()


def sauvegarder_ids_rejetes(ids: set, chemin: str = CHEMIN_REJETS):
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(sorted(ids), f, ensure_ascii=False, indent=2)


# ==========================================
# COLLECTE MULTI-SOURCES & PRÉ-FILTRAGE
# ==========================================
def tout_rassembler() -> pd.DataFrame:
    """Rassemble et filtre les offres provenant de toutes les sources."""
    print("\n🔍 [MatchCraft AI] Lancement de la collecte multi-sources...")

    df_general = collecter_offres(limites=5)
    offres_entreprises = collecter_offres_grands_groupes(
        mots_cles=MOTS_CLES_PAR_DEFAUT, limite=5
    )
    df_entreprises = pd.DataFrame(offres_entreprises)

    liste_df = [
        df for df in [df_general, df_entreprises]
        if isinstance(df, pd.DataFrame) and not df.empty
    ]

    if not liste_df:
        return pd.DataFrame()

    df_brut = pd.concat(liste_df, ignore_index=True)
    df_brut = df_brut[df_brut["job_url"].astype(str) != ""]
    df_brut = df_brut.drop_duplicates(subset=["job_url"], keep="first")

    offres_filtrees = [
        row for _, row in df_brut.iterrows()
        if est_stage_data_valide(str(row.get("title", "")), str(row.get("description", "")))
    ]

    print(f" Total scanné : {len(df_brut)} | Retenu après pré-filtrage : {len(offres_filtrees)}")
    return pd.DataFrame(offres_filtrees)


def alerter_si_production_arretee(nb_nouvelles: int):
    """
    Met le run en ROUGE si aucune lettre n'est sortie depuis trop longtemps, quelle
    qu'en soit la cause (modèle retiré, sources bloquées, filtre trop strict...).
    Surveiller les erreurs ne suffit pas : en 2026, le pipeline a tourné six
    semaines « au vert » sans rien produire.
    """
    jours = jours_sans_lettre(nb_nouvelles)
    if jours > JOURS_SANS_LETTRE_MAX:
        raise SystemExit(f"❌ Aucune lettre produite depuis {jours} jours — voir les logs.")


# ==========================================
# WORKFLOW PRINCIPAL DU MATCHCRAFT AGENT
# ==========================================
def execution_job():
    print(f"\n🚀 [MatchCraft AI] Démarrage de l'agent pour {GITHUB_USERNAME}...")

    cv_texte = lire_cv_pdf(CHEMIN_CV) if os.path.exists(CHEMIN_CV) else ""
    portfolio_texte = lire_portfolio_html(CHEMIN_PORTFOLIO) if os.path.exists(CHEMIN_PORTFOLIO) else ""
    if len(cv_texte.strip()) + len(portfolio_texte.strip()) < 200:
        # Sans dossier exploitable, le matching et le fact-check sont faussés : on arrête.
        raise SystemExit("❌ Ni CV ni portfolio exploitable dans data/ — arrêt de l'agent.")
    github_texte = lire_profil_github(GITHUB_USERNAME)

    # Purge initiale de la base locale
    historique = purger_historique(JOURS_RETENTION_MAX)
    ids_connus = {item["id"] for item in historique if item.get("id")}
    ids_rejetes = charger_ids_rejetes()

    offres = tout_rassembler()

    if offres.empty:
        print("❌ Aucune nouvelle opportunité qualifiée lors de ce scan.")
        sauvegarder_historique(historique)
        print("🏁 [MatchCraft AI] Fin du cycle.")
        alerter_si_production_arretee(0)
        return

    print(f"⚡ {len(offres)} offres prêtes pour évaluation agentique...\n")

    nb_echecs_techniques = 0
    nb_analysees_total = 0
    nb_nouvelles = 0

    for _, row in offres.iterrows():
        job_id = str(row.get("job_url", "")).strip()

        if not job_id or job_id in ids_connus or job_id in ids_rejetes:
            continue

        if nb_analysees_total >= MAX_OFFRES_PAR_RUN:
            print(f"⏸️ Plafond de {MAX_OFFRES_PAR_RUN} offres par passage atteint — le reste sera traité au prochain run.")
            break
        nb_analysees_total += 1
        entreprise = row.get("company", "Inconnue")
        titre = row.get("title", "Sans titre")
        raw_site = row.get("site", "Autre")
        source_plateforme = str(raw_site).capitalize() if raw_site else "Autre"
        description_job = str(row.get("description", "")).strip()

        if not description_job or description_job.lower() == "nan":
            description_job = f"Poste de {titre} chez {entreprise}."

        print(f"🤖 Analyse MatchCraft : '{titre}' chez {entreprise} ({source_plateforme})...")

        offre_dict = {
            "company": entreprise,
            "title": titre,
            "description": description_job,
            "url": job_id,
        }

        # Pipeline LLM (Matching + Storytelling + Lettre)
        try:
            analyse = analyser_et_rediger(
                offre=offre_dict,
                cv_texte=cv_texte,
                portfolio_texte=portfolio_texte,
                github_texte=github_texte,
            )
        except ErreurTechniqueMatchCraft as e:
            # Échec TECHNIQUE (API Groq, JSON malformé...) — jamais mis en cache
            # de rejet : l'offre doit pouvoir être retentée au prochain passage,
            # elle n'a pas été jugée sur le fond.
            nb_echecs_techniques += 1
            if "tokens per day" in str(e) or "rate_limit" in str(e):
                print("   └─ ⛔ Quota journalier Groq atteint — arrêt du passage (reprise au prochain run).")
                break
            print(f"   └─ ⚠️ Échec technique (non mémorisé, sera retenté) : {e}")
            time.sleep(random.uniform(1, 2))
            continue

        score = analyse.get("score_adequation", 0) if isinstance(analyse, dict) else 0

        if analyse and score >= SEUIL_SCORE_MIN:
            resultat = {
                "id": job_id,
                "title": titre,
                "company": entreprise,
                "url": job_id,
                "source": source_plateforme,
                "date_ajout": datetime.now().isoformat(),
                "statut": "A postuler",
                "score_adequation": score,
                "description": description_job,
                "besoin_cle_entreprise": analyse.get("besoin_cle_entreprise", "Non spécifié"),
                "preuve_technique_citee": analyse.get("preuve_technique_citee", "Aucune"),
                "points_forts": analyse.get("points_forts", []),
                "lettre_motivation": analyse.get("lettre_motivation", ""),
            }
            historique.append(resultat)
            ids_connus.add(job_id)
            nb_nouvelles += 1
            print(f"   └─  QUALIFIÉE ! (Score MatchCraft : {score}%)")
        else:
            # Ici, analyse est soit None (rejet qualité explicite : hallucination
            # persistante ou fidélité insuffisante — cf. agent.py), soit un score
            # réel sous le seuil. Dans les deux cas, c'est un jugement sur le fond
            # de l'offre : le mettre en cache de rejet est légitime et voulu.
            ids_rejetes.add(job_id)
            print(f"   └─  ÉCARTÉE (Score MatchCraft : {score}%)")

        time.sleep(random.uniform(1, 2))

    if nb_echecs_techniques:
        print(f"\n {nb_echecs_techniques} offre(s) non traitée(s) suite à un échec technique — seront retentées au prochain passage.")

    # Sauvegarde locale finale (avant toute alerte, pour ne rien perdre)
    sauvegarder_historique(historique)
    sauvegarder_ids_rejetes(ids_rejetes)
    print("\n [MatchCraft AI] Enregistrement local terminé avec succès !")

    # Run en ROUGE si le LLM est en panne (ex. modèle retiré) : plus de panne silencieuse.
    if nb_analysees_total and nb_echecs_techniques == nb_analysees_total:
        raise SystemExit("❌ Tous les appels LLM ont échoué (modèle retiré, clé invalide ou quota) — voir les logs.")
    alerter_si_production_arretee(nb_nouvelles)


if __name__ == "__main__":
    print("⚡ Démarrage du moteur MatchCraft AI...")
    execution_job()
