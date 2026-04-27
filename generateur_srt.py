import os
import whisper
from whisper.utils import get_writer

def generer_sous_titres():
    print("=== Générateur de Sous-titres avec Whisper ===")
    
    # 1. Récupération des entrées utilisateur
    dossier = input("Entrez le chemin absolu du dossier contenant les vidéos : ").strip()
    
    # Gestion des guillemets si l'utilisateur glisse-dépose un dossier dans le terminal
    if dossier.startswith('"') and dossier.endswith('"'):
        dossier = dossier[1:-1]
        
    if not os.path.isdir(dossier):
        print("Erreur : Le chemin spécifié n'est pas un dossier valide.")
        return

    langue = input("Entrez la langue (ex: 'fr' pour français, 'en' pour anglais) ou laissez vide pour la détection automatique : ").strip()

    # 2. Filtrage des fichiers vidéo
    extensions_video = ('.mp4', '.mkv', '.avi', '.mov', '.flv', '.wmv')
    videos = [f for f in os.listdir(dossier) if f.lower().endswith(extensions_video)]

    if not videos:
        print("Aucune vidéo trouvée dans le dossier spécifié.")
        return

    print(f"\n{len(videos)} vidéo(s) trouvée(s).")

    # 3. Chargement du modèle
    print("Chargement du modèle Whisper 'medium' en mémoire... (cela peut prendre quelques secondes)")
    # Si tu as une carte graphique compatible CUDA, Whisper l'utilisera automatiquement.
    modele = whisper.load_model("medium")

    # 4. Boucle de traitement pour chaque vidéo
    for video in videos:
        chemin_video = os.path.join(dossier, video)
        print(f"\n[En cours] Transcription de : {video}")

        # Configuration des options (ajout de la langue si spécifiée)
        options = {}
        if langue:
            options["language"] = langue

        try:
            # Lancement de la transcription
            resultat = modele.transcribe(chemin_video, **options)

            # 5. Création et sauvegarde du fichier SRT
            # Whisper possède un utilitaire natif pour écrire différents formats (srt, vtt, txt...)
            enregistreur_srt = get_writer("srt", dossier)
            enregistreur_srt(resultat, chemin_video)
            
            print(f"[Succès] Fichier SRT créé pour : {video}")
            
        except Exception as e:
            print(f"[Erreur] Impossible de traiter {video}. Détails : {e}")

    print("\n=== Terminé ! Toutes les vidéos ont été traitées. ===")

if __name__ == "__main__":
    generer_sous_titres()