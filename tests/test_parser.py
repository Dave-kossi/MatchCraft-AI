from src.agent import MAX_PORTFOLIO_CHARS
from src.controles import normaliser_espaces
from src.parser import lire_portfolio_html


def test_portfolio_transmis_en_entier_sans_coordonnees():
    texte = normaliser_espaces(lire_portfolio_html("data/portfolio.html"))
    assert len(texte) <= MAX_PORTFOLIO_CHARS, "le portfolio serait tronqué"
    for attendu in ("VentiRE", "MatchCraft AI", "PINNs", "RTE", "ordres de travail annotés", "Licence", "Anglais"):
        assert attendu in texte
    assert "+33" not in texte and "@gmail" not in texte
