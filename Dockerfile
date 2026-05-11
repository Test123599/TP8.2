FROM python:3.9-slim

# Dossier travail
WORKDIR /app

# Copier requirements
COPY requirements.txt .

# Installer dépendances
RUN pip install --no-cache-dir -r requirements.txt

# Copier tous les fichiers
COPY . .

# Exposer port FastAPI
EXPOSE 8000

# Lancer API
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]