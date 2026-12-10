# Ajouter un modèle FiveK

Le dossier [moyenne/](moyenne/) sert d’exemple. Utilise la même structure pour ta méthode.

```text
modeles/
  ma_methode/
    __init__.py
    modele.py
    entrainement.ipynb
    evaluation.ipynb
    entraines/
      ma-methode.zip
```

1. **Entraîner.** Adapte le [notebook d’entraînement de la Moyenne](moyenne/entrainement.ipynb). Garde le test de référence à 20 % des photos et la graine 0 pour le comparatif. Les cinq retouches d’une photo restent ensemble. Fais tes essais et ta validation croisée sur le train set.
2. **Publier.** Calcule les prédictions sur le test réservé à partir d’un modèle entraîné sur le train set. Tu peux ensuite entraîner la version destinée à la démo sur toutes les données. La dernière cellule publie le ZIP dans `entraines/` avec [`publier_modele`](catalogue.py), qui vérifie la fiche et teste une prédiction.
3. **Analyser.** Adapte le [notebook d’évaluation de la Moyenne](moyenne/evaluation.ipynb). Il lit le ZIP et détaille les scores par pli, les erreurs par expert et les paires les plus difficiles. Tu peux ajouter d’autres analyses dans ce notebook.
4. **Comparer.** Exécute [le notebook 05](05_evaluation_modeles.ipynb). Il retrouve les ZIP publiés, vérifie le CSV de référence et les paires du test, puis présente les mêmes métriques pour tous les modèles compatibles.

## Ridge, Boosting et MLP

Les dossiers [ridge/](ridge/), [boosting/](boosting/) et [mlp/](mlp/) suivent cette structure avec scikit-learn. Chaque `modele.py` définit `NOM`, une grille de départ `GRILLE` et `creer_modele(entrees, **hyperparametres)`. Le reste est commun et se trouve dans [`outils_sklearn.py`](outils_sklearn.py) :

- encodage one-hot de l’expert et standardisation des mesures dans un `Pipeline`, pour que `predict` reçoive directement le tableau de l’interface ;
- recherche de grille par validation croisée groupée par photo, sur le train set seulement ;
- comparaison de trois variantes avec les mêmes hyperparamètres : modèle commun avec 60 variables, modèle commun sans OneFormer, un modèle par expert (`ParExpert`) ;
- fiche du ZIP avec la variante et les hyperparamètres, pour reconstruire le modèle dans le notebook d’évaluation ;
- erreurs par tranche de luminosité de départ et importance des variables par permutation.

Les notebooks d’entraînement s’exécutent tels quels. Chaque `entrainement.ipynb` décrit la démarche de réglage suivie. La fin de chaque `evaluation.ipynb` contient les analyses propres à la méthode. La version de scikit-learn est fixée dans `interface/requirements.txt` : un modèle doit être publié avec la même version que celle de l’interface.

## Contenu du ZIP

| Fichier | Contenu |
| --- | --- |
| `modele.joblib` | Objet entraîné avec une méthode `predict(X)`. L’interface fournit `expert` suivi des entrées déclarées et attend trois écarts finis par ligne. Place le code de la classe dans un module Python importable. |
| `fiche.json` | Nom du modèle, dataset d’entraînement, entrées dans l’ordre attendu, cibles et experts disponibles. Pour utiliser les mesures OneFormer, indique dans `entrees` les colonnes voulues parmi celles de la [sélection du notebook 03](../creation_dataset/selection_oneformer.json). |
| `predictions-test.csv` | Pour le comparatif, les colonnes `photo_id`, `expert` et les trois `pred_delta_*`. La fiche contient l’empreinte du CSV dans `evaluation.sha256_dataset` et les paramètres du test dans `evaluation.part_test` et `evaluation.graine`. |
| `validation-croisee.csv` | Tableau facultatif contenant `pli`, `cible`, `MAE`, `RMSE`, `R²` et `Biais` pour l’évaluation détaillée. |
