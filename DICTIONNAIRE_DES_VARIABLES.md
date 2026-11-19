# Dictionnaire des variables du dataset FiveK

Le CSV contient 55 colonnes, dont 35 variables candidates ajoutées aux 20 colonnes initiales. Chaque ligne associe une photo du FiveK à une retouche experte. Une photo peut donc apparaître jusqu’à cinq fois. La paire `photo_id` et `expert` identifie une ligne. [Notebook de génération](02_generation_dataset_fivek.ipynb)

## Identification et annotations de scène

Les quatre annotations de scène viennent de `categories.txt` dans l’archive FiveK et sont rattachées à `nom_photo`. Les mesures de départ et les annotations sont communes aux cinq retouches d’une même photo.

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

- **Entrées du modèle de base** · `luminosite_base`, `contraste_base` et `chroma_base`. Les dimensions de départ sont disponibles pour des essais. Les annotations de scène peuvent servir d’entrées lorsqu’elles sont aussi disponibles ou estimées sur une nouvelle photo.
- **Style de retouche** · `expert` peut servir d’entrée si l’utilisateur choisit un style A à E au moment de la prédiction. Il permet aussi de comparer les retouches et les erreurs par expert.
- **Références de sortie** · Les trois `delta_*` sont les cibles. Les cinq colonnes `*_expert` servent à construire ou vérifier les cibles et à contrôler le rendu après retouche. Les fournir au modèle pendant l’entraînement créerait une fuite de données.
- **Partitions** · Utiliser `photo_id` pour regrouper toutes les versions d’une photo dans la même partition d’entraînement, de validation ou de test. Réserver `photo_id` et `nom_photo` à l’identification et aux jointures.

Implémentation des mesures et de l’export. [Mesures de base et expertes](fivek_images.py) · [Variables candidates](fivek_features.py) · [Export du CSV](fivek_dataset.py)

## Colonnes du dataset final

Le [notebook 04](04_fusion_dataset_fivek.ipynb) exporte `photo_id` et `expert` pour identifier les lignes, les mesures du DNG, les variables OneFormer et les trois `delta_*` comme cibles. Les mesures expertes et les annotations de scène servent aux fichiers de travail et d’exploration.

| Colonne ajoutée | Type et unité | Définition |
| --- | --- | --- |
| `nb_<categorie>` | Entier | Nombre d’instances pour un objet, par exemple `nb_person`. Une surface reçoit 1 si elle est retenue et 0 sinon, par exemple `nb_sky`. |
| `pourcentage_<categorie>` | Réel de 0 à 100 | Pourcentage de l’image couvert par la catégorie dans le relevé OneFormer. |

La catégorie est retenue sur une photo lorsque son `score_max` dépasse strictement le seuil choisi. Les deux variables valent zéro pour une catégorie absente ou écartée sur une photo analysée. Le seuil s’applique au couple photo–catégorie. Le comptage et la surface proviennent des masques calculés dans le notebook 03. Le fichier JSON associé au CSV fixe le seuil, la liste des catégories et l’ordre des entrées.
