# GIF-7005 · Retouche automatique avec MIT–Adobe FiveK

Le notebook explore les photos du FiveK et les retouches de cinq experts. Il mesure la luminosité, le contraste et la chroma sur les images et montre comment appliquer ces corrections à une photo de départ en Python.

## Reproduire l’exploration

1. Télécharge l’archive originale et consulte les licences de recherche sur le site du MIT. Place le dossier extrait dans `DATASET/fivek_dataset`, à côté du notebook. Il doit contenir `raw_photos/fivek.lrcat` et les originaux DNG. [MIT–Adobe FiveK](https://data.csail.mit.edu/graphics/fivek/)
2. Installe les dépendances dans un environnement Python 3.10. Les versions ont été vérifiées sous macOS avec Python 3.10.18.

   ```bash
   python3.10 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```

3. Ouvre [le notebook](01_exploration_et_preparation_fivek.ipynb), choisis le noyau Python de `.venv` et exécute toutes les cellules. Le notebook récupère les 25 TIFF officiels des cinq premières photos, puis crée le comparatif en quatre versions.

## Récupérer davantage de TIFF

Cette commande récupère les rendus de l’expert C pour les 100 premières photos et réutilise les fichiers déjà présents.

```bash
.venv/bin/python fivek_images.py download-tiffs --limit 100 --experts C
```

Le dossier `DATASET/` est local. Il contient les originaux, le catalogue et les TIFF téléchargés.
