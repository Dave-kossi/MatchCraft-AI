import os
from pypdf import PdfReader
from bs4 import BeautifulSoup


def lire_cv_pdf(chemin_pdf: str) -> str:
    """Extrait le texte brut du CV PDF."""
    if not os.path.exists(chemin_pdf):
        return "CV non trouvé."
    reader = PdfReader(chemin_pdf)
    texte = ""
    for page in reader.pages:
        texte += page.extract_text() or ""
    return texte


# Blocs du portfolio sans fait utile au matching : commentaires, démos, liens et
# coordonnées. Les écarter permet de transmettre TOUS les projets, la formation et
# les langues au LLM, sans lui envoyer le téléphone ni l'e-mail.
BLOCS_IGNORES = (
    ".ticker-strip, .rag-qa, .case-impact, .case-usage, .case-links, section.contact"
)


def lire_portfolio_html(chemin_html: str) -> str:
    """Extrait et nettoie le texte du Portfolio HTML."""
    if not os.path.exists(chemin_html):
        return "Portfolio non trouvé."
    with open(chemin_html, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "html.parser")

    for element in soup(["script", "style", "nav", "footer"]):
        element.decompose()
    for element in soup.select(BLOCS_IGNORES):
        element.decompose()

    return soup.get_text(separator=" ", strip=True)
