# GIF-7005 · Retouche automatique avec MIT–Adobe FiveK

Le notebook d’exploration examine les photos du FiveK et les retouches de cinq experts. Il mesure la luminosité, le contraste et le chroma et montre comment appliquer ces corrections à une photo de départ en Python. Le notebook de génération produit la table d’apprentissage.

- `creation_dataset/` contient les quatre notebooks, les scripts de génération et le dictionnaire des variables.
- `interface/` contient l’application Streamlit, avec la page de retouche, les modèles de référence et leur évaluation.
- `DATASET/` reste à la racine du dépôt et sert aux deux dossiers. Les commandes ci-dessous se lancent depuis la racine.

## Reproduire l’exploration

1. Télécharge l’archive originale et consulte les licences de recherche sur le site du MIT. Place le dossier extrait dans `DATASET/fivek_dataset` à la racine du dépôt. Il doit contenir `raw_photos/fivek.lrcat` et les originaux DNG. [MIT–Adobe FiveK](https://data.csail.mit.edu/graphics/fivek/)
2. Installe les dépendances dans un environnement Python 3.10. Les versions ont été vérifiées sous macOS avec Python 3.10.18.

   ```bash
   python3.10 -m venv .venv
   .venv/bin/python -m pip install -r creation_dataset/requirements.txt
   ```

3. Ouvre [le notebook d’exploration](creation_dataset/01_exploration_et_preparation_fivek.ipynb), choisis le noyau Python de `.venv` et exécute toutes les cellules. Le notebook récupère les 25 TIFF officiels des cinq premières photos, puis crée les comparatifs en quatre versions.

## Générer le dataset d’apprentissage

Ouvre [le notebook de génération](creation_dataset/02_generation_dataset_fivek.ipynb) avec le même noyau Python. Règle `premiere_photo` et `derniere_photo`, puis exécute la cellule. Par exemple, une plage de 1 à 100 produit `DATASET/fivek_tables/libraw_natif/fivek_0001_0100.csv`, avec jusqu’à 500 lignes.

Le [dictionnaire des variables](creation_dataset/DICTIONNAIRE_DES_VARIABLES.md) décrit les colonnes du CSV, leurs unités et leur rôle dans l’apprentissage.

Le notebook de génération peut être exécuté seul. Les variables de base sont calculées sur le rendu natif de LibRaw, orienté pour l’affichage. Le notebook réutilise les mesures des TIFF experts déjà calculées ainsi que les TIFF locaux. Il télécharge les autres un par un dans un dossier temporaire. Les mesures enregistrées pendant le calcul permettent de reprendre la génération après une interruption.

## Analyser les scènes avec OneFormer

Le script `creation_dataset/fivek_oneformer.py` applique le checkpoint OneFormer Swin-Tiny ADE20K aux DNG développés, réduits à 640 pixels sur le côté long. Le notebook de comparaison affiche le pilote visuel sur 30 photos, puis les graphiques et tableaux du corpus complet. [Notebook 03](creation_dataset/03_visualisation_detections_fivek.ipynb)

La section « OneFormer ADE20K sur les 5 000 photos » vérifie les CSV locaux. Elle peut les recréer depuis la base SQLite ou appeler le script pour les photos à analyser. Si le calcul est nécessaire, elle prépare au besoin un environnement dédié dans `DATASET/fivek_detections/.venv_oneformer`.

Pour lancer le script directement, utilise un environnement avec PyTorch et Transformers. Le calcul a été vérifié avec PyTorch 2.14.1 et Transformers 4.57.3. Le script télécharge le checkpoint et `ade20k_panoptic.json` au besoin. L’option `--modele` permet d’utiliser un dossier local déjà préparé. [Checkpoint utilisé](https://huggingface.co/shi-labs/oneformer_ade20k_swin_tiny/tree/05f2812b1eccf9909b3897777450f8d68148cafc) · [Catégories ADE20K](https://huggingface.co/datasets/shi-labs/oneformer_demo/blob/main/ade20k_panoptic.json)

```bash
.venv/bin/python creation_dataset/fivek_oneformer.py
```

Les résultats sur le rendu natif de LibRaw sont enregistrés dans `DATASET/fivek_detections/oneformer_fivek_libraw_natif`. Le script reprend les photos déjà analysées avec ce développement à partir du fichier SQLite. Le CSV par photo et catégorie indique la surface occupée et, pour les catégories d’objets, le nombre d’instances. Le CSV de fréquences donne la part des photos où chaque catégorie est repérée et la surface médiane sur ces photos.

## Assembler le dataset final

1. Exécute le notebook 02 avec `premiere_photo = 1` et `derniere_photo = 5000`. Le total attendu est de 25 000 paires photo–expert.
2. Exécute la section « OneFormer ADE20K sur les 5 000 photos » du notebook 03. Elle doit indiquer 5 000 photos analysées.
3. Exécute le [notebook 04](creation_dataset/04_fusion_dataset_fivek.ipynb). Il contrôle la couverture et la correspondance par identifiant et nom de photo, puis écrit le CSV d’apprentissage et son JSON dans `DATASET/fivek_final`.

La première cellule du notebook 04 utilise par défaut le CSV des 5 000 photos. Elle permet de régler `nombre_categories`, `seuil_score` et le CSV de mesures utilisé. Le fichier JSON associé indique les colonnes d’entrée, les trois cibles et les catégories à réutiliser pour les nouvelles photos.

## Exécuter toute la chaîne

```bash
.venv/bin/python creation_dataset/run_all.py
```

Le script exécute le notebook 01, le 02 sur la plage 1 à 5 000, la section OneFormer complète du 03, puis le 04. Chaque étape attend la fin de la précédente. La commande s’arrête si une cellule échoue ou si les résultats sont incomplets. Elle enregistre une copie des notebooks exécutés dans `DATASET/fivek_notebooks_executes` et le dataset final dans `DATASET/fivek_final`.

## Tester le dataset avec l’interface

Place le CSV final et son JSON dans `DATASET/fivek_final` si tu les as récupérés depuis le Drive. Installe les dépendances de l’interface dans l’environnement Python 3.10 du projet, puis lance-la.

```bash
.venv/bin/python -m pip install -r interface/requirements.txt
.venv/bin/python -m streamlit run interface/app.py
```

La page d’accueil « Retoucher une photo » est décrite plus bas. La page « Test du dataset », accessible par le menu en haut, regroupe trois onglets. L’onglet « Aperçu » contrôle la cohérence du dataset et montre la distribution des cibles par expert et leurs corrélations avec les entrées. L’onglet « Évaluation » entraîne les modèles choisis sur une partition groupée par `photo_id`, ou en validation croisée, et affiche MAE, RMSE, R² et biais par cible et par expert. L’onglet « Prédiction par photo » compare les valeurs réelles et prédites pour les cinq experts d’une photo du test. Le CSV peut aussi être téléversé depuis la barre latérale.

Le modèle de référence `Moyenne globale` prédit la moyenne d’entraînement des trois cibles. `Moyenne par expert` et deux régressions ridge servent de points de comparaison. Pour ajouter un modèle, écris une classe avec `fit(X, y)` et `predict(X)` dans [fivek_modeles.py](interface/fivek_modeles.py) et ajoute-la à `MODELES`. Elle apparaît alors dans l’interface. La même évaluation est disponible sans interface.

```bash
.venv/bin/python interface/fivek_evaluation.py DATASET/fivek_final/fivek_0001_5000_oneformer_top10_seuil0p5.csv
```

### Retoucher une nouvelle photo

La page d’accueil fonctionne comme une interface client. On glisse-dépose une photo non retouchée, on choisit un style, et la photo retouchée s’affiche avec un bouton de téléchargement en JPEG ou en TIFF 16 bits. Un RAW (DNG, CR2, NEF, ARW…) donne le résultat le plus fidèle. Un JPEG, PNG ou TIFF est aussi accepté.

Les réglages par défaut sont ceux du dataset FiveK. La page utilise `fivek_0001_5000_oneformer_top10_seuil0p5.csv` et son JSON, ou à défaut le premier CSV de `DATASET/fivek_final`. Elle entraîne le modèle « Ridge · toutes les entrées + expert » sur toutes les lignes, une seule fois par session. Le style par défaut est celui de l’expert C. Le dataset et le modèle se changent dans « Réglages avancés ».

1. Un RAW est développé avec les mêmes réglages LibRaw que le dataset. Les autres images sont lues avec leur profil ICC, ou en sRGB par défaut.
2. La page mesure les 40 entrées calculées sur le DNG, avec le même code que le dataset. Les entrées OneFormer sont calculées avec le checkpoint du notebook 03 si PyTorch et Transformers sont installés. Sinon, elles prennent la médiane du dataset.
3. Le modèle prédit les trois `delta_*` pour l’expert choisi, ou leur moyenne sur les cinq experts.
4. Un gain et un décalage de clarté visent la luminosité et le contraste prédits, puis un gain sur `a*` et `b*` vise le chroma.

« Détails de la retouche » donne les mesures avant, ciblées et obtenues, et les écarts prédits pour chaque expert. Le modèle a appris sur des RAW sans retouche, donc un JPEG déjà traité par l’appareil donne une correction moins fiable. [Page de retouche](interface/page_retouche.py) · [Calculs](interface/fivek_retouche.py)

## Récupérer davantage de TIFF

Cette commande récupère les rendus de l’expert C pour les 100 premières photos et réutilise les fichiers déjà présents.

```bash
.venv/bin/python creation_dataset/fivek_images.py download-tiffs --limit 100 --experts C
```

Le dossier `DATASET/` est local. Il contient les originaux, le catalogue et les TIFF téléchargés.
