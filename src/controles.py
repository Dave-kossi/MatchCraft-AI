"""
Contrôles déterministes appliqués aux lettres générées.

Tout ce qu'une règle simple peut vérifier est vérifié ici, en Python, sans appel
LLM : résultat reproductible, gratuit et testable (voir tests/test_controles.py).
"""
import re
from typing import Any, Dict, List

# "besoin 0", "besoins 5 et 6", "besoin id 3", "missions 13-16", "compétence 11"...
# mais pas "mission 6 mois".
_REF_BESOIN = (
    r"(?:besoins?|missions?|comp[ée]tences?|exigences?|soft[\s\-]skills?)"
    r"(?:[\s_]*ids?)?\s*(?:n°|#|:)?\s*\d+(?!\d|\s*(?:mois|ans?\b|jours?|semaines?|%))"
)
_RE_REF_BESOIN = re.compile(rf"\b{_REF_BESOIN}", re.IGNORECASE)
_RE_REF_ENTRE_PARENTHESES = re.compile(rf"\s*[(\[]\s*{_REF_BESOIN}[^)\]]*[)\]]", re.IGNORECASE)

# "[Nom Prénom]", "[Coordonnées]", "[Votre e-mail]"...
_RE_CHAMP_A_REMPLIR = re.compile(r"\[[^\]\n\d][^\]\n]{1,60}\]")

TERMES_META_INTERDITS = [
    "evidence pack", "l'evidence", "besoin_id", "besoins_entreprise",
    "score_adequation", "score d'adéquation", "niveau_correspondance",
    "aucune_preuve", "matching candidat", "projets_selectionnes",
    "facteur_differenciant",
]

# Pratiques souvent demandées par les offres et facilement attribuées à tort au
# candidat. Absentes de son dossier, elles sont signalées au vérificateur.
PRATIQUES_SENSIBLES = {
    "tests unitaires": r"tests?\s+unitaires?|unit tests?",
    "micro-services": r"micro[\s\-\u2010\u2011]?services?",
    "Docker": r"docker",
    "Kubernetes": r"kubernetes|k8s",
    "MLflow": r"mlflow",
    "Airflow": r"airflow",
    "Spark": r"(?:py)?spark",
    "Databricks": r"databricks",
    "Snowflake": r"snowflake",
    "Azure": r"azure",
    "AWS": r"aws",
    "GCP": r"gcp|google cloud",
    "LangChain / LangGraph": r"lang(?:chain|graph)",
    "fine-tuning": r"fine[\s\-\u2010\u2011]?tuning",
}


def normaliser_espaces(texte: str) -> str:
    """Réduit les blancs : pypdf en insère entre chaque mot, ce qui gaspille le budget."""
    return re.sub(r"\s+", " ", texte or "").strip()


def nettoyer_lettre(lettre: str, nom_candidat: str) -> str:
    """Corrige sans appel LLM les défauts de forme dont la correction est certaine."""
    texte = _RE_REF_ENTRE_PARENTHESES.sub("", lettre)
    texte = re.sub(r"\*\*(.+?)\*\*", r"\1", texte)

    # Signature : on retire les lignes finales faites uniquement de champs vides.
    lignes = texte.rstrip().split("\n")
    signature_vide = False
    while lignes:
        reste = _RE_CHAMP_A_REMPLIR.sub("", lignes[-1])
        if lignes[-1].strip() and re.sub(r"[\s\-–—|,·/:]", "", reste):
            break
        signature_vide = signature_vide or bool(lignes[-1].strip())
        lignes.pop()
    texte = "\n".join(ligne.rstrip() for ligne in lignes)

    if signature_vide or nom_candidat.lower() not in texte[-200:].lower():
        texte = f"{texte}\n\n{nom_candidat}"
    return texte.strip()


def anomalies_de_forme(lettre: str) -> List[str]:
    """Défauts restants après nettoyage : ils imposent une réécriture."""
    anomalies = [f"repère interne « {m.group(0)} »" for m in _RE_REF_BESOIN.finditer(lettre)]
    anomalies += [f"champ non rempli « {m.group(0)} »" for m in _RE_CHAMP_A_REMPLIR.finditer(lettre)]
    minuscule = lettre.lower()
    anomalies += [f"terme interne « {t} »" for t in TERMES_META_INTERDITS if t in minuscule]
    return anomalies


def _nombres(texte: str) -> set:
    texte = re.sub(r"(?<=\d)[\s\u00a0\u202f](?=\d{3}\b)", "", texte).replace(",", ".")
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", texte)}


def chiffres_sans_source(lettre: str, *sources: str) -> List[str]:
    """
    Nombres de la lettre absents du dossier candidat et de l'offre.
    Ignorés : petits entiers (≤ 12, énumérations et durées) et années.
    """
    connus = set()
    for source in sources:
        connus |= _nombres(source or "")
    connus |= {round(n * 100, 4) for n in connus if n <= 1}   # 0.997 -> 99.7 %

    suspects = []
    for n in sorted(_nombres(lettre)):
        if n.is_integer() and (n <= 12 or 1990 <= n <= 2060):
            continue
        if any(abs(n - c) < 1e-6 for c in connus):
            continue
        # "plus de 700" est exact si la source dit 763.
        arrondi = re.search(rf"plus de\s+{n:g}\b", re.sub(r"(?<=\d)\s(?=\d{{3}}\b)", "", lettre))
        if not (arrondi and any(n < c <= n * 1.1 for c in connus)):
            suspects.append(f"{n:g}")
    return suspects


def pratiques_sans_preuve(lettre: str, dossier_candidat: str) -> List[str]:
    """Pratiques citées dans la lettre mais absentes du dossier candidat."""
    return [
        nom for nom, motif in PRATIQUES_SENSIBLES.items()
        if re.search(rf"\b(?:{motif})\b", lettre, re.IGNORECASE)
        and not re.search(rf"\b(?:{motif})\b", dossier_candidat, re.IGNORECASE)
    ]


def _cle(texte: str) -> str:
    """Forme comparable : minuscules, sans ponctuation, tirets ni espaces."""
    return re.sub(r"[\W_]+", "", str(texte).lower())


def problemes_confirmes(signales: List[Any], lettre: str, dossier_candidat: str) -> List[Dict[str, str]]:
    """
    Arbitre en Python les alertes du vérificateur LLM, qui signale parfois des
    faits exacts. Une alerte est retenue si le terme est bien dans la lettre et :
    - type "absent" : s'il est réellement introuvable dans le dossier ;
    - type "mauvais_projet" : toujours (Python ne sait pas trancher ce cas).
    """
    cle_lettre, cle_dossier = _cle(lettre), _cle(dossier_candidat)
    retenus = []
    for p in signales:
        if not isinstance(p, dict):
            continue
        terme = _cle(p.get("terme", ""))
        if not terme or terme not in cle_lettre:
            continue
        if p.get("type") != "mauvais_projet" and terme in cle_dossier:
            continue
        retenus.append({"terme": str(p.get("terme")), "extrait": str(p.get("extrait", ""))})
    return retenus
