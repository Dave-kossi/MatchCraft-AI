import os

# Le client Groq exige une clé à l'import ; aucun test ne fait d'appel réseau.
os.environ.setdefault("GROQ_API_KEY", "cle-factice")
