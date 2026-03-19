"""
config.py
=========
Carga de variables de entorno desde el archivo .env.
Debe importarse antes de usar openai_service para que
la API key esté disponible en el entorno.
"""

from dotenv import load_dotenv
import os

# Buscar .env en la carpeta padre (raíz del proyecto)
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '..', '.env'))

# Verificar que la API key está presente
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise EnvironmentError(
        "\n\n"
        "  ❌  OPENAI_API_KEY no encontrada.\n"
        "  Crea un archivo .env en la raíz del proyecto con:\n"
        "      OPENAI_API_KEY=sk-...\n"
        "  (copia .env.example y rellénalo)\n"
    )