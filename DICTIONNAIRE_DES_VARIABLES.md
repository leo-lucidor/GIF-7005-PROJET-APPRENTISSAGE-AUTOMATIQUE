# Dictionnaire des variables du dataset FiveK

Le **dataset final** exporté par le notebook 04 contient **25 000 lignes et 65 colonnes**. Chaque ligne correspond à une retouche pour l’une des 5 000 photos et la paire `photo_id` et `expert` l’identifie. Les 65 colonnes comprennent 2 identifiants, 40 entrées calculées sur le RAW développé, 20 entrées OneFormer et 3 cibles. [Notebook de fusion](04_fusion_dataset_fivek.ipynb)

Le **CSV intermédiaire** du notebook 02 contient 55 colonnes. Il inclut les annotations de scène et les mesures des TIFF experts utilisées pour construire les cibles. Les définitions ci-dessous couvrent les deux étapes. [Notebook de génération](02_generation_dataset_fivek.ipynb)

## Identification et annotations de scène

Les identifiants du dataset final sont `photo_id` et `expert`. Dans le CSV intermédiaire, les quatre annotations de scène viennent de `categories.txt` dans l’archive FiveK et sont rattachées à `nom_photo`. Les mesures de départ et les annotations sont communes aux cinq retouches d’une même photo.

| Colonne | Type | Définition et valeurs |
| --- | --- | --- |
| `photo_id` | Entier | Numéro de la photo, extrait du préfixe du fichier DNG. Par exemple, `a0001-jmac_DSC1459.dng` donne `1`. |
| `nom_photo` | Texte | Nom du DNG sans l’extension, par exemple `a0001-jmac_DSC1459`. Il permet de retrouver le DNG et les TIFF correspondants. |
| `expert` | Catégorie | Auteur de la retouche complète, identifié par `A`, `B`, `C`, `D` ou `E`. |
| `sujet` | Catégorie | Sujet principal annoté. `people` pour les personnes, `animals` pour les animaux, `nature` pour la nature, `man_made` pour les éléments construits ou fabriqués, `abstract` pour les scènes abstraites. |
| `lieu` | Catégorie | Type de lieu. `indoor` pour l’intérieur, `outdoor` pour l’extérieur, `unknown` pour un lieu indéterminé. |
| `moment` | Catégorie | Moment de la journée. `day` pour le jour, `dusk` pour le crépuscule, `night` pour la nuit, `unknown` pour un moment indéterminé. |
| `eclairage` | Catégorie | Type d’éclairage. `sun_sky` pour la lumière naturelle du soleil ou du ciel, `artificial` pour la lumière artificielle, `mixed` pour un mélange des deux. |

Une case vide indique une annotation absente. La valeur textuelle `unknown`, utilisée pour `lieu` et `moment`, est conservée telle quelle lorsqu’elle figure dans la source.

## Comment les mesures sont obtenues

- **Base** · Le DNG est développé avec LibRaw en utilisant la balance des blancs de l’appareil et en désactivant l’éclaircissement automatique. Les mesures utilisent tous les pixels du rendu natif, orienté selon les métadonnées du DNG.
- **Expert** · Le TIFF officiel 16 bits contient l’ensemble de la retouche. Il est lu avec son profil colorimétrique et son orientation.
- **Mesures communes** · Les deux images sont converties en CIELAB et mesurées à pleine résolution. La clarté d’un pixel est ramenée à l’intervalle de 0 à 1 en divisant `L*` par 100 et en bornant le résultat. Le contraste global est l’écart entre les 95ᵉ et 5ᵉ percentiles de cette clarté. Le chroma d’un pixel est `C* = √(a*² + b*²)`.

| Colonne | Type et unité | Définition |
| --- | --- | --- |
| `luminosite_base` | Réel, de 0 à 1 | Moyenne de la clarté normalisée du DNG développé. |
| `contraste_base` | Réel, de 0 à 1 | Écart `P95 − P5` de la clarté normalisée du DNG développé. |
| `chroma_base` | Réel, en unités `C*` | Moyenne du chroma calculé pour chaque pixel du DNG développé. |
| `largeur_base` | Entier, en pixels | Largeur du rendu natif de LibRaw après orientation. |
| `hauteur_base` | Entier, en pixels | Hauteur du rendu natif de LibRaw après orientation. |
| `luminosite_expert` | Réel, de 0 à 1 | Moyenne de la clarté normalisée du TIFF expert. |
| `contraste_expert` | Réel, de 0 à 1 | Écart `P95 − P5` de la clarté normalisée du TIFF expert. |
| `chroma_expert` | Réel, en unités `C*` | Moyenne du chroma calculé pour chaque pixel du TIFF expert. |
| `largeur_expert` | Entier, en pixels | Largeur du TIFF expert après application de son orientation. |
| `hauteur_expert` | Entier, en pixels | Hauteur du TIFF expert après application de son orientation. |

## Cibles à prédire

| Colonne | Type et unité | Calcul et interprétation |
| --- | --- | --- |
| `delta_luminosite` | Réel signé, de −1 à 1 | `luminosite_expert − luminosite_base`. Un écart positif indique une clarté moyenne plus élevée après retouche. |
| `delta_contraste` | Réel signé, de −1 à 1 | `contraste_expert − contraste_base`. Un écart positif indique une plage de clarté centrale plus large après retouche. |
| `delta_chroma` | Réel signé, en unités `C*` | `chroma_expert − chroma_base`. Un écart positif indique une intensité moyenne des couleurs plus élevée après retouche. |

Les deltas comparent le résultat complet de l’expert au développement de base. Ils incluent les effets de tous les réglages appliqués et les différences entre les moteurs de rendu.

## Variables candidates supplémentaires

Ces 35 variables sont calculées **uniquement sur le DNG développé**, une fois par photo. Le choix des mesures, des seuils et des échelles repose sur des hypothèses formulées avant l’entraînement. Leur pouvoir prédictif reste à évaluer séparément pour chaque cible. Dans les tableaux suivants, « clarté » désigne `L* / 100` borné entre 0 et 1, et les proportions sont exprimées de 0 à 1.

### Distribution de la clarté

| Colonne | Unité | Définition |
| --- | --- | --- |
| `clarte_p05` | Clarté normalisée | 5ᵉ percentile de clarté, représentatif des tons sombres. |
| `clarte_p25` | Clarté normalisée | 25ᵉ percentile de clarté, ou premier quartile. |
| `clarte_p50` | Clarté normalisée | Médiane de clarté. |
| `clarte_p75` | Clarté normalisée | 75ᵉ percentile de clarté, ou troisième quartile. |
| `clarte_p95` | Clarté normalisée | 95ᵉ percentile de clarté, représentatif des tons clairs. |
| `clarte_ecart_type` | Clarté normalisée | Écart-type de la clarté sur l’ensemble des pixels. |
| `part_clarte_inf_05` | Proportion | Part des pixels dont `L* < 5`. |
| `part_clarte_inf_10` | Proportion | Part des pixels dont `L* < 10`. |
| `part_clarte_sup_90` | Proportion | Part des pixels dont `L* > 90`. |
| `part_clarte_sup_95` | Proportion | Part des pixels dont `L* > 95`. |

### Répartition de la clarté dans l’image

| Colonne | Unité | Définition |
| --- | --- | --- |
| `clarte_centre` | Clarté normalisée | Clarté moyenne dans le rectangle central, sur environ la moitié de la largeur et la moitié de la hauteur. |
| `clarte_bords` | Clarté normalisée | Clarté moyenne des pixels situés à l’extérieur de ce rectangle. |
| `clarte_haut` | Clarté normalisée | Clarté moyenne de la moitié supérieure. |
| `clarte_bas` | Clarté normalisée | Clarté moyenne de la moitié inférieure. |

### Contraste local et contours

Ces mesures utilisent une carte de clarté ramenée à 512 pixels sur son côté le plus long lorsque l’image est plus grande. Chaque pixel réduit est la moyenne d’un bloc rectangulaire du DNG développé. Le contraste d’une case est l’écart-type de la clarté de ses pixels. Les moyennes et dispersions entre cases donnent le même poids à chaque case.

| Colonne | Unité | Définition |
| --- | --- | --- |
| `contraste_local_4x4` | Clarté normalisée | Moyenne des contrastes des cases d’une grille 4 × 4. |
| `contraste_local_16x16` | Clarté normalisée | Moyenne des contrastes des cases d’une grille 16 × 16. |
| `dispersion_contraste_local_16x16` | Clarté normalisée | Écart-type des contrastes des cases de la grille 16 × 16. |
| `part_contours_marques` | Proportion | Part des paires de pixels voisins horizontalement et verticalement dont la différence absolue de clarté est au moins égale à `0,05`. |

### Intensité et dominante des couleurs

| Colonne | Unité | Définition |
| --- | --- | --- |
| `chroma_p10` | `C*` | 10ᵉ percentile du chroma par pixel. |
| `chroma_p50` | `C*` | Médiane du chroma par pixel. |
| `chroma_p90` | `C*` | 90ᵉ percentile du chroma par pixel. |
| `chroma_p95` | `C*` | 95ᵉ percentile du chroma par pixel. |
| `chroma_ecart_type` | `C*` | Écart-type du chroma sur l’ensemble des pixels. |
| `part_pixels_neutres` | Proportion | Part des pixels dont `C* < 5`. |
| `part_pixels_fortement_colores` | Proportion | Part des pixels dont `C* ≥ 40`. |
| `lab_a_moyenne` | `a*` | Moyenne de la composante vert–rouge de CIELAB. Les valeurs négatives indiquent le côté vert, les valeurs positives le côté rouge. |
| `lab_b_moyenne` | `b*` | Moyenne de la composante bleu–jaune de CIELAB. Les valeurs négatives indiquent le côté bleu, les valeurs positives le côté jaune. |
| `lab_a_ecart_type` | `a*` | Écart-type de la composante vert–rouge. |
| `lab_b_ecart_type` | `b*` | Écart-type de la composante bleu–jaune. |

### Répartition des teintes

La teinte est l’angle `atan2(b*, a*)`, exprimé en degrés entre 0° inclus et 360° exclu. Les parts sont calculées parmi les pixels dont `C* ≥ 5`. Elles totalisent 1 lorsqu’au moins un pixel est admissible. Les six parts valent 0 pour une image dont tous les pixels sont sous ce seuil.

| Colonne | Unité | Définition |
| --- | --- | --- |
| `part_teinte_000_060` | Proportion | Part des pixels admissibles dont la teinte est dans `[0°, 60°)`. |
| `part_teinte_060_120` | Proportion | Part des pixels admissibles dont la teinte est dans `[60°, 120°)`. |
| `part_teinte_120_180` | Proportion | Part des pixels admissibles dont la teinte est dans `[120°, 180°)`. |
| `part_teinte_180_240` | Proportion | Part des pixels admissibles dont la teinte est dans `[180°, 240°)`. |
| `part_teinte_240_300` | Proportion | Part des pixels admissibles dont la teinte est dans `[240°, 300°)`. |
| `part_teinte_300_360` | Proportion | Part des pixels admissibles dont la teinte est dans `[300°, 360°)`. |

## Utilisation pour l’apprentissage

- **Entrées** · Le champ `entrees` du schéma JSON liste les 60 variables utilisables sur une nouvelle photo. Un premier modèle peut utiliser les trois mesures globales `luminosite_base`, `contraste_base` et `chroma_base`, puis être comparé à un modèle qui utilise davantage de variables.
- **Style de retouche** · Le schéma du dataset final classe `expert` parmi les identifiants. Cette colonne permet de comparer les erreurs par expert. Un modèle conditionné sur l’expert peut l’utiliser si un style A à E est choisi à la prédiction.
- **Références de sortie** · Les trois `delta_*` sont les cibles. Les cinq colonnes `*_expert` servent à construire ou vérifier les cibles et à contrôler le rendu après retouche. Les fournir au modèle pendant l’entraînement créerait une fuite de données.
- **Partitions** · Utiliser `photo_id` pour regrouper toutes les versions d’une photo dans la même partition d’entraînement, de validation ou de test. Réserver `photo_id` et `nom_photo` à l’identification et aux jointures.

Implémentation des mesures et de l’export. [Mesures de base et expertes](fivek_images.py) · [Variables candidates](fivek_features.py) · [Export du CSV](fivek_dataset.py)

## Colonnes du dataset final

Le fichier `fivek_0001_5000_oneformer_top10_seuil0p5.csv` utilise les dix catégories OneFormer les plus fréquentes sur les 5 000 photos au seuil choisi. Les colonnes `nom_photo`, `sujet`, `lieu`, `moment`, `eclairage` et les cinq colonnes `*_expert` sont propres au CSV intermédiaire.

| Catégorie OneFormer | Colonne de comptage ou de présence | Interprétation de cette colonne | Colonne de surface |
| --- | --- | --- | --- |
| Personne | `nb_person` | Nombre de personnes détectées | `pourcentage_person` |
| Ciel | `nb_sky` | Présence du ciel | `pourcentage_sky` |
| Arbre | `nb_tree` | Présence d’arbres | `pourcentage_tree` |
| Mur | `nb_wall` | Présence de murs | `pourcentage_wall` |
| Bâtiment | `nb_building` | Présence de bâtiments | `pourcentage_building` |
| Plante | `nb_plant` | Présence de plantes | `pourcentage_plant` |
| Sol | `nb_floor` | Présence d’un sol au sens de la classe `floor` | `pourcentage_floor` |
| Herbe | `nb_grass` | Présence d’herbe | `pourcentage_grass` |
| Panneau | `nb_signboard` | Nombre de panneaux détectés | `pourcentage_signboard` |
| Trottoir | `nb_sidewalk` | Présence de trottoirs | `pourcentage_sidewalk` |

Un comptage est un entier positif ou nul. Une présence vaut 1 si la catégorie est retenue, sinon 0. Une surface est le pourcentage de l’image couvert par les masques de la catégorie, exprimé de 0 à 100.

Le notebook 04 retient une catégorie sur une photo quand le score maximal de ses masques dépasse strictement **0,50** pour cet export. Il reprend alors le comptage et la surface agrégés par le notebook 03 pour ce couple photo–catégorie. Les deux colonnes valent zéro pour une catégorie absente ou écartée. Si les réglages du notebook 04 changent, le JSON associé à chaque CSV donne le seuil, les catégories et l’ordre exact des entrées.
