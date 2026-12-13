# GIF-7005 · Retouche automatique avec MIT–Adobe FiveK

Le notebook d’exploration examine les photos du FiveK et les retouches de cinq experts. Il mesure la luminosité, le contraste et le chroma et montre comment appliquer ces corrections à une photo de départ en Python. Le notebook de génération produit la table d’apprentissage.

- `creation_dataset/` contient les quatre notebooks, les scripts de génération et le dictionnaire des variables.
- `interface/` contient la page Streamlit de retouche.
- `modeles/` contient les outils communs et un dossier par méthode. Le dossier `moyenne/` contient le code des variantes par moyenne et le modèle par expert entraîné.
- `DATASET/` contient le dataset final versionné et les fichiers de génération conservés localement. Les commandes ci-dessous se lancent depuis la racine.

## Évolution par rapport à la proposition

La proposition prévoyait une classification : prédire si un couple de réglages `brightness` et `contrast` est jugé acceptable, à partir des jugements binaires du jeu *Acceptable Photographic Tonal Adjustments*, qui porte sur 500 photos du FiveK. Le projet réalisé traite à la place une **régression** sur les 5 000 photos du FiveK complet. Pour chaque photo et chacun des cinq experts, il prédit les écarts de luminosité, de contraste et de chroma entre le développement brut et la retouche de l’expert. On passe ainsi de 500 photos à 25 000 paires photo–expert, avec des cibles continues mesurées directement sur les rendus, et le modèle peut suivre le style d’un expert choisi. La régression logistique et la forêt aléatoire sont remplacées par Ridge, le gradient boosting et un MLP, adaptés à la régression.

Le reste de la démarche annoncée est conservé :

- **Données et protocole :** les caractéristiques sont mesurées sur la photo de départ, et les ensembles d’entraînement et de test sont séparés par photo.
- **Comparaisons :** une référence qui ignore l’image (la moyenne par expert) sert de point de comparaison, et le réglage des hyperparamètres se fait par validation croisée.
- **Analyses :** les erreurs sont étudiées selon la luminosité de départ, et une catégorie de scène est obtenue avec un modèle préentraîné (OneFormer).
- **Démonstration :** l’interface montre les photos avant et après la retouche.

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
3. Exécute le [notebook 04](creation_dataset/04_fusion_dataset_fivek.ipynb). Il contrôle la couverture et la correspondance par identifiant et nom de photo, puis écrit le CSV d’apprentissage et son JSON dans `DATASET/fivek_final`. Sa dernière section analyse la variabilité entre les cinq experts : style moyen, accord photo par photo et part de la variance due à l’expert.

La première cellule du notebook 04 permet de choisir le CSV de mesures et utilise par défaut celui des 5 000 photos. La section « Variables OneFormer retenues » du notebook 03 présente les dix catégories et le seuil communs à la fusion et à l’interface. Ils sont définis dans [`selection_oneformer.json`](creation_dataset/selection_oneformer.json). Le JSON associé au CSV final décrit les colonnes d’entrée et les trois cibles.

## Exécuter toute la chaîne

```bash
.venv/bin/python creation_dataset/run_all.py
```

Le script exécute le notebook 01, le 02 sur la plage 1 à 5 000, la section OneFormer complète du 03, puis le 04. Chaque étape attend la fin de la précédente. La commande s’arrête si une cellule échoue ou si les résultats sont incomplets. Elle enregistre une copie des notebooks exécutés dans `DATASET/fivek_notebooks_executes` et le dataset final dans `DATASET/fivek_final`.

## Retoucher une photo

Installe les dépendances dans l’environnement Python 3.10 du projet, puis lance l’interface.

```bash
.venv/bin/python -m pip install -r interface/requirements.txt
.venv/bin/python -m streamlit run interface/app.py
```

Choisis un modèle et, quand il prend en charge les styles, un expert. Dépose une photo pour afficher l’avant/après et télécharger le résultat en JPEG ou en RAW (DNG). L’interface découvre les archives dans le sous-dossier `entraines/` de chaque méthode. Le modèle reçoit toujours une photo développée depuis un RAW, avec les mêmes réglages LibRaw que le dataset. Un fichier RAW (DNG, CR2, CR3, NEF, ARW, ORF, RW2, RAF, PEF ou SRW) est développé directement. Une image déjà développée (JPEG, PNG, HEIC, WebP, TIFF, dont les photos prises ou choisies dans la galerie d’un téléphone) est d’abord convertie en DNG linéaire : profil ICC et orientation EXIF appliqués, courbe de tonalité retirée, pixels en sRGB linéaire 16 bits avec une matrice couleur neutre. Ce DNG suit ensuite exactement la lecture des DNG du FiveK. La conversion ne recrée pas les données du capteur : un vrai RAW reste préférable, l’interface le rappelle. Le DNG téléchargé contient le rendu retouché au même format linéaire, non compressé (environ 6 octets par pixel).

Pour chaque photo importée, l’interface calcule les 40 mesures d’image et exécute OneFormer. Elle conserve les 20 valeurs correspondant aux dix catégories retenues dans le notebook 03. Chaque modèle de retouche reçoit les entrées déclarées dans sa fiche. La correction règle la clarté pour atteindre la luminosité et le contraste prédits, puis cherche le gain sur `a*` et `b*` qui donne le chroma prédit une fois l’image convertie en sRGB. Un simple rapport des chromas resterait en dessous de la cible, car la conversion ramène dans le gamut sRGB les couleurs trop saturées. Le checkpoint OneFormer est téléchargé au premier import s’il manque localement.

## Entraîner et publier un modèle

Après un clone ou un pull, les notebooks d’entraînement peuvent charger directement les 25 000 lignes du dataset final. Le CSV contient les mesures et les cibles calculées à partir du MIT–Adobe FiveK. [CSV d’apprentissage](DATASET/fivek_final/fivek_0001_5000_oneformer_top10_seuil0p5.csv) · [Schéma JSON](DATASET/fivek_final/fivek_0001_5000_oneformer_top10_seuil0p5.json) · [Source MIT–Adobe FiveK](https://data.csail.mit.edu/graphics/fivek/)

Chaque méthode a un notebook d’entraînement et un notebook d’évaluation dans son dossier. Installe les dépendances de `creation_dataset/requirements.txt` et `interface/requirements.txt` dans le même environnement Python 3.10 pour utiliser les notebooks et charger les archives.

Le [guide d’ajout d’un modèle](modeles/README.md) décrit la structure d’un dossier et le format du ZIP. Le dossier [Moyenne](modeles/moyenne/) contient un exemple complet, avec le [notebook d’entraînement](modeles/moyenne/entrainement.ipynb) et le [modèle publié](modeles/moyenne/entraines/moyenne-par-expert.zip).

## Évaluer les modèles

Le [notebook d’évaluation de la Moyenne](modeles/moyenne/evaluation.ipynb) présente le détail des scores de validation croisée, les erreurs par expert et les exemples difficiles. Il lit les résultats déjà publiés dans le ZIP.

Le [notebook 05](modeles/05_evaluation_modeles.ipynb) réunit les scores des modèles sur le même test. Par défaut, le test de référence réserve 20 % des photos avec la graine 0. Le notebook vérifie l’empreinte du CSV et toutes les paires photo–expert.

## Récupérer davantage de TIFF

Cette commande récupère les rendus de l’expert C pour les 100 premières photos et réutilise les fichiers déjà présents.

```bash
.venv/bin/python creation_dataset/fivek_images.py download-tiffs --limit 100 --experts C
```

Les originaux, le catalogue et les TIFF téléchargés sont conservés localement dans `DATASET/`.
