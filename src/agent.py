import json
import os
import time
from typing import Any, Dict, List, Optional

from groq import Groq

from src.controles import (
    anomalies_de_forme,
    chiffres_sans_source,
    nettoyer_lettre,
    normaliser_espaces,
    pratiques_sans_preuve,
    problemes_confirmes,
)


# ============================================================
# CONFIGURATION
# ============================================================

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


class ErreurTechniqueMatchCraft(Exception):
    """
    Levée quand analyser_et_rediger échoue pour une raison technique (API Groq
    indisponible après retries, JSON malformé...) — PAS pour un rejet qualité
    légitime (hallucination, score insuffisant), qui reste un `return None` normal.
    main.py doit attraper spécifiquement cette exception pour éviter de mettre
    l'offre en cache de rejet permanent suite à un problème transitoire.
    """
    pass

MODEL_LEGER = "openai/gpt-oss-20b"      # analyse offre, fact-check, critique — reasoning_effort="low". Quota journalier (TPD) distinct de gpt-oss-120b. (qwen3.6-27b retiré par Groq le 14/09/2026)
MODEL_REDACTION = "openai/gpt-oss-120b"  # matching + rédaction — bénéficient du raisonnement, reasoning_effort="low"

# Répartir le pipeline sur 2 modèles distincts au lieu d'un seul exploite le fait
# que Groq applique un quota (RPM/RPD/TPM) SÉPARÉ par modèle. Avec 5 appels/offre
# sur un seul modèle, on tape un seul quota ~5x plus vite. En scindant 3 appels
# structurés (Qwen, reasoning="none", zéro coût de raisonnement) et 2 appels qui
# ont vraiment besoin de jugement (gpt-oss-120b, reasoning="low"), chaque modèle
# absorbe moins de charge sur son propre quota. Les chiffres exacts de quota
# évoluent régulièrement chez Groq — a vérifier console.groq.com/settings/limits
# plutôt que de se fier à un chiffre figé en dur ici.

SCORE_REGENERATION_SEUIL = 7
SCORE_MINIMUM_VALIDATION = 7

MAX_RETRIES_API = 3

# Offre gratuite Groq : 8 000 tokens par minute et par modèle, réponse maximale
# (max_tokens) comprise. Une requête plus grosse est refusée (erreur 413).
LIMITE_TOKENS_REQUETE = 7600
CARACTERES_PAR_TOKEN = 3.8      # mesuré à environ 4,2 sur les prompts du projet : estimation prudente
REPONSE_MINIMALE = 1200
RETRY_BASE_DELAY = 2

MAX_OFFRE_CHARS = 6000
MAX_CV_CHARS = 5000
MAX_PORTFOLIO_CHARS = 13000
MAX_GITHUB_CHARS = 6000

NOM_CANDIDAT = os.getenv("NOM_CANDIDAT", "Kossi Noumagno")

# ============================================================
# OUTILS GÉNÉRIQUES
# ============================================================

def _nettoyer_texte(texte: Optional[str]) -> str:
    if not texte:
        return ""
    return str(texte).replace("\x00", " ").strip()


def _extraits_candidat(cv_texte: str, portfolio_texte: str, github_texte: str) -> Dict[str, str]:
    """
    Extraits du dossier candidat transmis au matching ET au vérificateur : les
    deux étapes travaillent ainsi sur la même source. Les blancs sont réduits
    avant la coupe, sinon la fin du CV (formation, langues) était perdue.
    """
    return {
        "cv": normaliser_espaces(_nettoyer_texte(cv_texte))[:MAX_CV_CHARS] or "(non fourni)",
        "portfolio": normaliser_espaces(_nettoyer_texte(portfolio_texte))[:MAX_PORTFOLIO_CHARS],
        "github": _nettoyer_texte(github_texte)[:MAX_GITHUB_CHARS],
    }


def _json_valide(contenu: str) -> Dict[str, Any]:
    if not contenu:
        raise ValueError("Réponse LLM vide.")
    try:
        return json.loads(contenu)
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON invalide retourné par le modèle : {e}")


def _budget_reponse(messages: List[Dict[str, str]], max_tokens: int) -> int:
    """Réduit la réponse maximale pour que la requête entière tienne dans la limite Groq."""
    entree = sum(len(m["content"]) for m in messages) / CARACTERES_PAR_TOKEN
    disponible = int(LIMITE_TOKENS_REQUETE - entree)
    if disponible < REPONSE_MINIMALE:
        raise ValueError(f"Requête trop longue pour l'offre Groq gratuite (~{int(entree)} tokens en entrée).")
    return min(max_tokens, disponible)


def _appel_groq(
    messages: List[Dict[str, str]],
    model: str,
    temperature: float,
    max_tokens: int,
    json_mode: bool = True,
    reasoning_effort: str = "low",
):
    """
    Centralise tous les appels Groq — retry automatique, backoff progressif, JSON strict si demandé.

    reasoning_effort : openai/gpt-oss-* n'accepte que low/medium/high (pas de vrai
    "off" — on utilise "low" pour ces appels). qwen/qwen3.6-27b accepte "none" pour
    désactiver complètement le raisonnement — utilisé pour les 3 étapes purement
    structurées (analyse offre, fact-check, critique) qui n'ont pas besoin de
    chaîne de raisonnement. Sans ce contrôle, le raisonnement interne peut épuiser
    tout le budget max_tokens avant que le JSON final ne soit généré → erreur Groq
    "max completion tokens reached before generating a valid document" / failed_generation
    vide. Chaque appelant passe la valeur adaptée à son modèle — voir chaque fonction.
    reasoning_format="hidden" retire le raisonnement du contenu retourné (recommandé
    par Groq en mode JSON — seuls "hidden" et "parsed" sont supportés avec response_format).
    """
    kwargs = {
        "messages": messages,
        "model": model,
        "temperature": temperature,
        "max_tokens": _budget_reponse(messages, max_tokens),
        "reasoning_effort": reasoning_effort,
        "reasoning_format": "hidden",
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    derniere_erreur = None
    for tentative in range(1, MAX_RETRIES_API + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as e:
            derniere_erreur = e
            print(f"⚠️ Erreur Groq (tentative {tentative}/{MAX_RETRIES_API}) : {e}")
            if "json_validate_failed" in str(e):
                # À température identique, le modèle reproduit le même JSON invalide.
                kwargs["temperature"] = min(1.0, kwargs["temperature"] + 0.3)
            if tentative < MAX_RETRIES_API:
                time.sleep(RETRY_BASE_DELAY * tentative)

    raise RuntimeError(f"Échec définitif de l'appel Groq après {MAX_RETRIES_API} tentatives : {derniere_erreur}") from derniere_erreur


# ============================================================
# 1. ANALYSE DE L'OFFRE
# ============================================================

def _analyser_offre(offre: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyse uniquement l'offre : missions, compétences, technologies, mots-clés.
    Aucun matching candidat n'est effectué ici.

    Chaque besoin reçoit un "id" numérique stable — c'est CET id, et non une
    reformulation du texte, qui sera réutilisé à l'étape de matching. Ça évite
    qu'une paraphrase du LLM entre deux appels fasse échouer silencieusement
    le calcul du score (cf. version précédente, qui comparait des sous-chaînes
    de texte entre deux appels LLM indépendants — fragile).
    """
    description = _nettoyer_texte(offre.get("description", ""))[:MAX_OFFRE_CHARS]

    prompt = f"""
Tu es un expert en recrutement technique et en analyse d'offres
Data Science, IA, Machine Learning et Software Engineering.

Analyse UNIQUEMENT l'offre ci-dessous.

OFFRE
-----
Titre :
{offre.get("title", "")}

Entreprise :
{offre.get("company", "")}

Description :
{description}

OBJECTIF

Extrais les besoins réels de l'entreprise sans inventer d'informations.

Pour chaque besoin important, assigne-lui un "id" numérique séquentiel
commençant à 0 (0, 1, 2...). Cet id sera réutilisé tel quel à l'étape
suivante — ne le change jamais et ne le confonds pas avec un autre besoin.

Pour chaque besoin :
1. Reprends fidèlement le besoin exprimé dans l'offre.
2. Identifie son type : mission / compétence / technologie / soft_skill / formation / autre
3. Évalue son importance : high / medium / low
4. Identifie les mots-clés métier réellement présents.

IMPORTANT :
- Ne transforme pas une information générique en exigence.
- Ne suppose aucune technologie absente de l'offre.
- Ne complète pas l'offre avec tes connaissances générales.
- Les éléments doivent être traçables au texte fourni.

Réponds UNIQUEMENT en JSON valide.

FORMAT :

{{
  "poste": "...",
  "entreprise": "...",
  "secteur": "...",
  "enjeu_principal": "...",

  "besoins": [
    {{
      "id": 0,
      "texte": "...",
      "type": "mission",
      "importance": "high"
    }}
  ],

  "technologies": ["Python", "SQL"],
  "mots_cles_metier": ["mot-clé 1", "mot-clé 2"],
  "niveau_recherche": "...",
  "type_contrat": "stage / alternance / emploi / inconnu"
}}
"""

    response = _appel_groq(
        messages=[
            {"role": "system", "content": "Tu es un analyste d'offres rigoureux. Tu n'inventes aucune information."},
            {"role": "user", "content": prompt},
        ],
        model=MODEL_LEGER,
        temperature=0.1,
        max_tokens=3500,
        json_mode=True,
        reasoning_effort="low",
    )

    resultat = _json_valide(response.choices[0].message.content)

    # Garde-fou : si le modèle a oublié un id ou l'a mal typé, on le régénère
    # nous-mêmes par position plutôt que de laisser le matching échouer plus tard.
    for i, besoin in enumerate(resultat.get("besoins", [])):
        if not isinstance(besoin.get("id"), int):
            besoin["id"] = i

    return resultat


# ============================================================
# 2. MATCHING CANDIDAT / OFFRE
# ============================================================

def _matcher_candidat(
    analyse_offre: Dict[str, Any],
    dossier: Dict[str, str],
) -> Dict[str, Any]:
    """
    Analyse la correspondance entre les besoins de l'entreprise (identifiés
    par leur id, pas leur texte) et les preuves réelles disponibles dans le
    dossier candidat. Cette étape ne rédige PAS la lettre.
    """
    besoins = json.dumps(analyse_offre.get("besoins", []), ensure_ascii=False)

    prompt = f"""
Tu es un expert senior en recrutement Data Science / IA.

Ta mission est de déterminer objectivement la correspondance entre une
offre et le dossier réel d'un candidat.

OFFRE ANALYSÉE
==============

Entreprise : {analyse_offre.get("entreprise", "")}
Poste : {analyse_offre.get("poste", "")}

Besoins (chacun a un "id" — RÉUTILISE cet id exact dans ta réponse,
ne reformule jamais le texte du besoin) :
{besoins}

Technologies :
{json.dumps(analyse_offre.get("technologies", []), ensure_ascii=False)}

DOSSIER CANDIDAT
================

[CV]
{dossier["cv"]}

[PORTFOLIO]
{dossier["portfolio"]}

[GITHUB]
{dossier["github"]}

RÈGLES ABSOLUES

1. Tu ne peux utiliser qu'une information réellement présente dans les documents candidat.
2. Une technologie n'est considérée comme maîtrisée que si elle apparaît explicitement dans les sources.
3. Une métrique ne peut être utilisée que si elle apparaît explicitement dans les sources.
4. Ne transforme jamais une compétence supposée en expérience.
5. Si aucune preuve ne correspond à un besoin, indique "aucune_preuve".
6. Distingue : preuve forte / preuve partielle / compétence transférable / absence de preuve.
7. Le matching doit être basé sur les besoins précis de l'offre, pas uniquement sur le domaine général.
8. Identifie les deux projets les plus pertinents maximum.
9. Le facteur différenciant doit être basé sur un fait vérifiable.
10. Ne rédige aucune lettre à cette étape.
11. Pour chaque correspondance, indique "besoin_id" (l'entier exact fourni ci-dessus) — JAMAIS "besoin" en texte libre.

FORMAT JSON STRICT :

{{
  "correspondances": [
    {{
      "besoin_id": 0,
      "niveau_correspondance": "forte",
      "preuve": "...",
      "source": "CV / Portfolio / GitHub",
      "projet": "..."
    }}
  ],

  "projets_selectionnes": [
    {{
      "nom": "...",
      "description_factuelle": "...",
      "technologies": [],
      "metriques": [],
      "sources": [],
      "besoins_couverts": [],
      "niveau_preuve": "forte"
    }}
  ],

  "facteur_differenciant": "...",
  "points_forts": [],
  "gaps": [],
  "competences_transferables": []
}}
"""

    response = _appel_groq(
        messages=[
            {
                "role": "system",
                "content": "Tu es un évaluateur de candidature extrêmement factuel. Toute affirmation doit être soutenue par une preuve présente dans les documents.",
            },
            {"role": "user", "content": prompt},
        ],
        model=MODEL_REDACTION,
        temperature=0.1,
        max_tokens=3000,
        json_mode=True,
        reasoning_effort="low",
    )

    return _json_valide(response.choices[0].message.content)


# ============================================================
# 3. CALCUL DU SCORE D'ADEQUATION (côté Python — jamais inventé par le LLM)
# ============================================================

def _calculer_score_adequation(analyse_offre: Dict[str, Any], matching: Dict[str, Any]) -> int:
    """
    Calcule le score en Python à partir des jugements qualitatifs du LLM.
    Le matching besoin ↔ correspondance se fait par ID, pas par comparaison
    de texte — fiable même si les deux appels LLM ne formulent pas le besoin
    à l'identique.
    """
    poids = {"high": 5, "medium": 3, "low": 1}
    correspondances = {"forte": 5, "partielle": 3, "transferable": 2, "faible": 1, "aucune_preuve": 0}

    besoins = analyse_offre.get("besoins", [])
    resultats = matching.get("correspondances", [])

    if not besoins:
        return 0

    resultats_par_id: Dict[int, List[Dict[str, Any]]] = {}
    for resultat in resultats:
        bid = resultat.get("besoin_id")
        if isinstance(bid, int):
            resultats_par_id.setdefault(bid, []).append(resultat)

    score_total = 0
    score_max = 0

    for besoin in besoins:
        importance = besoin.get("importance", "medium")
        poids_besoin = poids.get(importance, 3)
        besoin_id = besoin.get("id")

        score_max += poids_besoin * 5

        meilleure_correspondance = 0
        for resultat in resultats_par_id.get(besoin_id, []):
            niveau = resultat.get("niveau_correspondance", "aucune_preuve")
            meilleure_correspondance = max(meilleure_correspondance, correspondances.get(niveau, 0))

        score_total += poids_besoin * meilleure_correspondance

    if score_max == 0:
        return 0

    return round((score_total / score_max) * 100)


# ============================================================
# 4. CONSTRUCTION DE L'EVIDENCE PACK
# ============================================================

def _construire_evidence_pack(analyse_offre: Dict[str, Any], matching: Dict[str, Any]) -> Dict[str, Any]:
    """
    Contexte transmis au rédacteur, qui ne reçoit jamais le CV/portfolio/GitHub bruts.

    Les identifiants numériques des besoins n'en font PAS partie : ils servent
    uniquement au calcul du score. Transmis au rédacteur, ils finissaient dans
    les lettres (« besoin 0 », « missions 13-16 »).

    Ce pack est produit par un LLM : il n'est pas une preuve. C'est pourquoi
    _verifier_faits compare la lettre au dossier d'origine, pas à ce résumé.
    """
    besoins = analyse_offre.get("besoins", [])
    texte_par_id = {b.get("id"): b.get("texte", "") for b in besoins}

    correspondances = [
        {
            "besoin": texte_par_id[c.get("besoin_id")],
            "niveau": c.get("niveau_correspondance", ""),
            "preuve": c.get("preuve", ""),
            "projet": c.get("projet", ""),
        }
        for c in matching.get("correspondances", [])
        if c.get("besoin_id") in texte_par_id
    ]
    projets = [
        {cle: valeur for cle, valeur in p.items() if cle != "besoins_couverts"}
        for p in matching.get("projets_selectionnes", [])
    ]

    return {
        "entreprise": analyse_offre.get("entreprise", ""),
        "poste": analyse_offre.get("poste", ""),
        "enjeu_principal": analyse_offre.get("enjeu_principal", ""),
        "besoins": [b.get("texte", "") for b in besoins],
        "mots_cles_metier": analyse_offre.get("mots_cles_metier", []),
        "correspondances": correspondances,
        "projets_selectionnes": projets,
        "facteur_differenciant": matching.get("facteur_differenciant", ""),
        "points_forts": matching.get("points_forts", []),
        "competences_NON_possedees": matching.get("gaps", []),
        "competences_transferables": matching.get("competences_transferables", []),
    }


# ============================================================
# 5. RÉDACTION DE LA LETTRE
# ============================================================

def _rediger_lettre(offre: Dict[str, Any], evidence_pack: Dict[str, Any], retour_critique: Optional[str] = None) -> str:
    """Génère la lettre à partir de l'Evidence Pack. Le modèle n'a pas le droit d'inventer une nouvelle preuve."""
    evidence = json.dumps(evidence_pack, ensure_ascii=False)
    description_offre = _nettoyer_texte(offre.get("description", ""))[:MAX_OFFRE_CHARS]

    revision = ""
    if retour_critique:
        revision = f"""
RÉVISION OBLIGATOIRE

La précédente lettre a été critiquée pour :
{retour_critique}

Supprime chaque affirmation signalée au lieu de la reformuler. Ne crée aucune nouvelle information.
"""

    system_prompt = f"""
Tu es un rédacteur expert en candidatures Data Science, Machine Learning
et Intelligence Artificielle.

Tu rédiges une lettre de motivation professionnelle, naturelle, spécifique
à l'entreprise et fondée uniquement sur des preuves vérifiées.

POSTURE : Un recruteur reçoit des centaines de candidatures pour cette offre.
Chaque phrase doit répondre implicitement à "pourquoi ce candidat plutôt
qu'un autre profil Data/IA de même niveau" — via des faits précis fournis
ci-dessous, jamais via des superlatifs.

ENTREPRISE : {offre.get("company", "")}
POSTE : {offre.get("title", "")}

FAITS AUTORISÉS (usage interne — ne jamais nommer cette source dans le texte) :
{evidence}

RÈGLES ABSOLUES

1. N'invente aucune expérience.
2. N'invente aucune technologie.
3. N'invente aucune métrique.
4. N'invente aucune responsabilité exercée par le candidat.
5. Utilise uniquement les projets présents dans "projets_selectionnes", et
   n'associe à un projet que les technologies listées pour ce projet.
6. Si une compétence demandée n'a pas de preuve directe, utilise uniquement
   une compétence transférable réellement présente dans "competences_transferables".
7. Ne prétends jamais que le candidat maîtrise une technologie simplement
   parce qu'elle est demandée dans l'offre.
   Les éléments de "competences_NON_possedees" n'ont jamais été pratiqués : ne
   les attribue jamais au candidat. Le plus sûr est de ne pas en parler.
8. Ne dis jamais "je suis le candidat idéal".
9. Évite : "je suis convaincu que", "passionné depuis toujours", "dynamique
   et motivé", "atout pour votre équipe", "excellent candidat", "correspond parfaitement".
10. La différenciation ("facteur_differenciant") doit apparaître à travers
    les faits eux-mêmes, jamais être proclamée directement.
11. Le vocabulaire métier de l'entreprise doit être utilisé naturellement.
12. La lettre doit rester humaine, pas un rapport technique.
13. Varie la formulation de l'accroche d'une lettre à l'autre — évite les
    tournures d'ouverture répétitives type "correspond exactement à la mission de X".
14. N'utilise JAMAIS dans le texte de la lettre des termes qui désignent le
    processus d'analyse lui-même (ex: "Evidence Pack", "score", "matching",
    "besoin identifié par l'analyse"...). Ces éléments sont des outils de
    rédaction internes, invisibles pour le recruteur — appuie-toi sur les faits
    qu'ils contiennent sans jamais les nommer.

STRUCTURE
- Objet
- Accroche contextualisée
- Pourquoi cette entreprise / ce poste
- Deux preuves concrètes maximum
- Correspondance avec les missions
- Projection
- Demande d'entretien
- Formule de politesse

FORMAT
Texte brut uniquement. Pas de JSON. Pas de Markdown. Pas de titre "Lettre de motivation".
Ne numérote jamais les besoins ou missions de l'offre. Signe « {NOM_CANDIDAT} »,
sans champ à remplir entre crochets.

LONGUEUR
Environ 350 à 500 mots.

{revision}
"""

    user_prompt = f"""
DESCRIPTION DE L'OFFRE :
{description_offre}

Rédige maintenant la lettre.
"""

    response = _appel_groq(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        model=MODEL_REDACTION,
        temperature=0.35,
        max_tokens=2600,
        json_mode=False,
        reasoning_effort="low",
    )

    lettre = response.choices[0].message.content
    if not lettre:
        raise ValueError("Le modèle n'a retourné aucune lettre.")

    return nettoyer_lettre(lettre, NOM_CANDIDAT)


# ============================================================
# 6. CONTRÔLE FACTUEL
# ============================================================

def _verifier_faits(
    lettre: str,
    dossier: Dict[str, str],
    offre: Dict[str, Any],
    alertes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compare la lettre au dossier candidat D'ORIGINE (CV, portfolio, GitHub).
    `alertes` : points repérés par les contrôles Python, à examiner en priorité.
    """
    points_a_examiner = "\n".join(f"- {a}" for a in alertes or []) or "- aucun"

    prompt = f"""
Tu es un fact-checker extrêmement strict.

Compare la lettre avec le dossier d'origine du candidat.

DOSSIER CANDIDAT
================
[CV]
{dossier["cv"]}

[PORTFOLIO]
{dossier["portfolio"]}

[GITHUB]
{dossier["github"]}

OFFRE VISÉE : {offre.get("title", "")} chez {offre.get("company", "")}

LETTRE
======
{lettre}

POINTS SIGNALÉS PAR UN CONTRÔLE AUTOMATIQUE
{points_a_examiner}

Liste UNIQUEMENT les affirmations sur le candidat contredites ou absentes du
dossier : diplôme, technologie, métrique, volume, réalisation, responsabilité.
Avant de signaler un point, cherche-le dans les trois parties du dossier.

Ne signale jamais :
- ce qui est dans le dossier, même formulé autrement ;
- ce qui décrit l'entreprise ou l'offre ;
- les motivations, les projections, ce que le candidat veut apprendre ;
- ce que la lettre ne dit pas.

Pour chaque problème :
- "extrait" : le passage fautif, recopié mot pour mot depuis la lettre ;
- "terme" : le nom ou le chiffre précis en cause, le plus court possible ;
- "type" : "absent" si ce terme n'est nulle part dans le dossier,
  "mauvais_projet" s'il y est mais pour un autre projet que celui de la lettre.

Réponds UNIQUEMENT en JSON. Liste vide si tout est correct :
{{"problemes": [{{"extrait": "...", "terme": "...", "type": "absent"}}]}}
"""

    response = _appel_groq(
        messages=[
            {
                "role": "system",
                "content": "Tu vérifies des faits. Tu ne signales que des erreurs réelles, extrait à l'appui.",
            },
            {"role": "user", "content": prompt},
        ],
        model=MODEL_LEGER,
        temperature=0,
        max_tokens=2500,
        json_mode=True,
        reasoning_effort="medium",
    )

    signales = _json_valide(response.choices[0].message.content).get("problemes")
    if not isinstance(signales, list):
        raise ValueError("problemes doit être une liste JSON.")

    retenus = problemes_confirmes(signales, lettre, "\n".join(dossier.values()))
    if len(retenus) < len(signales):
        print(f"  ⚖️ {len(signales) - len(retenus)} alerte(s) du vérificateur écartée(s) : terme présent dans le dossier.")
    return {
        "fidelite_factuelle_ok": not retenus,
        "faits_non_verifies": [f"{p['terme']} (« {p['extrait']} »)" for p in retenus],
        "score_fidelite": max(0, 10 - 2 * len(retenus)),
        "justification": "",
    }


# ============================================================
# 7. CRITIQUE QUALITATIVE
# ============================================================

def _critiquer_lettre(lettre: str, offre: Dict[str, Any], evidence_pack: Dict[str, Any]) -> Dict[str, Any]:
    """Critique la qualité : personnalisation, adéquation, clarté, différenciation, style."""
    # Le vérificateur juge les faits ; la critique n'a besoin que des attentes et des
    # projets. Ce contexte réduit compense en partie le dossier transmis au vérificateur.
    evidence = json.dumps(
        {cle: evidence_pack.get(cle) for cle in ("enjeu_principal", "besoins", "projets_selectionnes")},
        ensure_ascii=False,
    )

    prompt = f"""
Tu es un recruteur senior spécialisé en Data Science et IA.

OFFRE :
Entreprise : {offre.get("company")}
Poste : {offre.get("title")}

ATTENTES ET PROJETS :
{evidence}

LETTRE :
{lettre}

Évalue la lettre sur 10.

CRITÈRES :
1. Adéquation avec l'offre
2. Personnalisation
3. Pertinence des projets
4. Pouvoir différenciant
5. Clarté
6. Ton professionnel
7. Absence de phrases creuses
8. Absence de répétitions
9. Capacité à donner envie d'un entretien

Ne pénalise pas une lettre parce qu'elle ne prétend pas maîtriser une
technologie qui n'est pas prouvée.

Réponds UNIQUEMENT en JSON :
{{
  "score": 0,
  "adequation_ok": true,
  "differenciation_suffisante": true,
  "style_ok": true,
  "justification": "...",
  "points_a_corriger": []
}}
"""

    response = _appel_groq(
        messages=[
            {"role": "system", "content": "Tu es un critique de lettres de motivation exigeant mais objectif."},
            {"role": "user", "content": prompt},
        ],
        model=MODEL_LEGER,
        temperature=0,
        max_tokens=2500,
        json_mode=True,
        reasoning_effort="low",
    )

    resultat = _json_valide(response.choices[0].message.content)

    try:
        score = int(resultat.get("score", 0))
    except (TypeError, ValueError):
        score = 0
    score = max(0, min(10, score))

    return {
        "score": score,
        "adequation_ok": resultat.get("adequation_ok", False),
        "differenciation_suffisante": resultat.get("differenciation_suffisante", False),
        "style_ok": resultat.get("style_ok", False),
        "justification": str(resultat.get("justification", "")),
        "points_a_corriger": resultat.get("points_a_corriger", []),
    }


# ============================================================
# CONTRÔLE COMPLET D'UNE LETTRE (Python d'abord, LLM ensuite)
# ============================================================

def _controler(lettre: str, dossier: Dict[str, str], offre: Dict[str, Any]) -> Dict[str, Any]:
    """Applique les contrôles Python puis le vérificateur LLM à une version de la lettre."""
    dossier_complet = "\n".join(dossier.values())
    texte_offre = f"{offre.get('title', '')} {offre.get('description', '')}"

    forme = anomalies_de_forme(lettre)
    chiffres = chiffres_sans_source(lettre, dossier_complet, texte_offre)
    alertes = [
        f"« {p} » n'apparaît pas dans le dossier : le candidat prétend-il l'avoir pratiqué ?"
        for p in pratiques_sans_preuve(lettre, dossier_complet)
    ]
    return {
        "forme": forme,
        "chiffres": chiffres,
        "verification": _verifier_faits(lettre, dossier, offre, alertes),
    }


def _motifs_de_rejet(controle: Dict[str, Any]) -> List[str]:
    """Liste vide = lettre acceptable sur la forme et sur les faits."""
    motifs = [f"À supprimer : {a}" for a in controle["forme"]]
    motifs += [f"Chiffre absent du dossier et de l'offre : {c}" for c in controle["chiffres"]]

    verification = controle["verification"]
    if not verification["fidelite_factuelle_ok"] or verification["score_fidelite"] < SCORE_MINIMUM_VALIDATION:
        faits = json.dumps(verification["faits_non_verifies"], ensure_ascii=False)
        motifs.append(f"Faits non vérifiés : {faits}. {verification['justification']}")
    return motifs


# ============================================================
# 8. PIPELINE PRINCIPAL
# ============================================================

def analyser_et_rediger(
    offre: Dict[str, Any],
    cv_texte: str,
    portfolio_texte: str,
    github_texte: str,
) -> Optional[Dict[str, Any]]:
    """
    Pipeline MatchCraft AI :
    OFFRE → ANALYSE → MATCHING (par besoin_id) → SCORE PYTHON → REDACTION
          → CONTROLES PYTHON → FACT CHECK (sur le dossier d'origine) → CRITIQUE
          → REGENERATION éventuelle (une seule, puis mêmes contrôles) → RESULTAT
    """
    try:
        print(f"🔍 MatchCraft AI — {offre.get('title')} chez {offre.get('company')}")

        dossier = _extraits_candidat(cv_texte, portfolio_texte, github_texte)

        print("  1️⃣ Analyse de l'offre...")
        analyse_offre = _analyser_offre(offre)

        print("  2️⃣ Matching candidat/offre...")
        matching = _matcher_candidat(analyse_offre, dossier)

        score_adequation = _calculer_score_adequation(analyse_offre, matching)
        print(f"  📊 Score d'adéquation : {score_adequation}/100")

        evidence_pack = _construire_evidence_pack(analyse_offre, matching)

        print("  3️⃣ Rédaction de la lettre...")
        lettre = _rediger_lettre(offre, evidence_pack)

        print("  4️⃣ Contrôles automatiques et vérification factuelle...")
        controle = _controler(lettre, dossier, offre)

        print("  5️⃣ Critique qualitative...")
        critique = _critiquer_lettre(lettre, offre, evidence_pack)

        motifs = _motifs_de_rejet(controle)
        if critique["score"] < SCORE_REGENERATION_SEUIL:
            motifs.append(critique["justification"])
            motifs.extend(str(p) for p in critique["points_a_corriger"])

        if motifs:
            print("  🔄 Lettre à corriger — régénération...")
            lettre = _rediger_lettre(offre, evidence_pack, retour_critique="- " + "\n- ".join(motifs))

            # Le contenu a changé : aucun ancien verdict n'est réutilisé.
            controle = _controler(lettre, dossier, offre)
            motifs = _motifs_de_rejet(controle)
            if motifs:
                print(f"  🚫 Lettre rejetée après régénération : {' | '.join(motifs)}")
                return None

            critique = _critiquer_lettre(lettre, offre, evidence_pack)

        verification = controle["verification"]
        nb_mots = len(lettre.split())
        print(f"  ✅ Lettre validée ({nb_mots} mots)")

        projets = matching.get("projets_selectionnes", [])

        return {
            # Identification
            "entreprise": offre.get("company", ""),
            "poste": offre.get("title", ""),

            # Matching
            "score_adequation": score_adequation,
            "enjeu_principal": analyse_offre.get("enjeu_principal", ""),
            "besoins_entreprise": analyse_offre.get("besoins", []),

            # Preuves
            "projets_selectionnes": projets,
            "points_forts": matching.get("points_forts", []),
            "gaps": matching.get("gaps", []),
            "facteur_differenciant": matching.get("facteur_differenciant", ""),

            # Contrôle qualité
            "score_fidelite": verification.get("score_fidelite", 0),
            "score_lettre": critique.get("score", 0),
            "validation_factuelle": verification.get("fidelite_factuelle_ok", False),

            # Lettre finale
            "lettre_motivation": lettre,
            "nb_mots": nb_mots,

            # Métadonnées
            "modele_analyse": MODEL_LEGER,
            "modele_matching": MODEL_REDACTION,
            "modele_redaction": MODEL_REDACTION,

            # --- Alias de compatibilité avec l'ancien schéma (utilisés par app.py) ---
            # Évite que le dashboard affiche silencieusement "N/A" sur ces deux champs
            # tant qu'app.py n'a pas été mis à jour pour lire le nouveau schéma enrichi.
            "besoin_cle_entreprise": analyse_offre.get("enjeu_principal", ""),
            "preuve_technique_citee": ", ".join(p.get("nom", "") for p in projets),
        }

    except Exception as e:
        print(f"🚨 Erreur globale MatchCraft AI : {e}")
        # IMPORTANT : on NE retourne PAS None ici. Un None est traité par main.py
        # comme un rejet qualité légitime et mis en cache DÉFINITIVEMENT dans
        # data/offres_rejetees.json. Une erreur technique (API Groq indisponible,
        # JSON malformé, rate-limit...) est transitoire — l'offre doit pouvoir être
        # retentée au prochain run, pas bannie pour toujours à cause d'un problème
        # qui n'a rien à voir avec sa pertinence réelle. On propage donc une
        # exception dédiée que main.py peut distinguer d'un rejet normal.
        raise ErreurTechniqueMatchCraft(str(e)) from e
