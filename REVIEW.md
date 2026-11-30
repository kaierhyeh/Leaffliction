# Review Leaffliction — basée sur le sujet

Revue de `main` (`18c2155`) + correctifs Distribution et predict (non commités).
Tests faits sur des copies de `leaves/` (dataset non modifié).

## Verdict

Le cœur est solide : le modèle livré fait **96,12 % en validation sur
1442 images**, sans fuite train/validation. Il reste **1 point bloquant** (`signature.txt` ;
les points 2 et 3 sont réglés) et plusieurs cas limites qui plantent ou mentent.

## ✅ Validé

| Exigence du sujet | Constat |
|---|---|
| Validation > 90 % sur ≥ 100 images | ✅ 96,12 % sur 1442 images, chaque classe ≥ 94 % |
| Aucune connaissance du set de validation | ✅ Split sur les originaux avant l'augmentation, mean/std calculés sur train seul, 0 original partagé entre train et validation |
| Zip = apprentissages + images augmentées | ✅ `model.pt`, `train/` équilibré (1312 images par classe), `validation/`, `exemple/` |
| Distribution : pie + bar par type de plante, colonnes nommées d'après les dossiers | ✅ (corrigé, voir point 3) |
| Augmentation : ≥ 6 types affichés, nommés `image_Flip.JPG`… | ✅ 9 types |
| Augmentation `-src` : équilibrage | ✅ 12/5 → 12/12 |
| Transformation : ≥ 6 transformations + histogramme, `-h`, `-src -dst -mask` | ✅ 7 transformations + histogramme ; 5 images → 5 masques (35 fichiers sans filtre) |
| predict : original + image transformée + classe | ✅ Prédit `Apple_rust` correctement |
| flake8, dataset absent de git | ✅ |

## 🔴 Bloquant

1. **`signature.txt` absent** → note de 0 selon le sujet.
   `shasum images_learnings.zip > signature.txt` puis commit.
   Ensuite, ne plus régénérer le zip ni réentraîner.
2. ~~**`predict.py` exige 2 arguments, le sujet n'en donne qu'un.**~~
   **✅ Réglé.** L'image est le seul argument obligatoire, et le modèle passe
   en option `-model` (défaut `images_learnings/model.pt`, relatif au dossier
   courant : lancer depuis la racine où le zip est extrait).
   Vérifié :
   - `predict.py <image>` → `Apple_rust` ;
   - `-model <chemin>` → OK ;
   - modèle absent → `predict Erreur : No such file…`, sans traceback.

   flake8 OK, README mis à jour.
3. ~~**Distribution ne fait pas de graphiques par type de plante.**~~
   **✅ Réglé.** `fruitdict[plante][dossier] = nb d'images`, puis une figure
   (bar + pie) par plante avec le titre `<plante> class distribution`.
   Vérifié : `leaves/images` → 2 figures (Apple 4 classes, Grape 4 classes) ;
   un mini-dataset `Apple/` → 1 figure. flake8 OK, README mis à jour.

## 🟠 Important : cas limites (le sujet prévient : tests sur petits datasets)

4. ~~**L'équilibrage plante si le déséquilibre est fort.**~~
   **✅ Réglé.** `balance_class` parcourt les 9 augmentations par tours
   mélangés. Au-delà de 9 copies par image, le numéro du tour est ajouté au
   nom (`_Flip1`, `_Crop2`…), donc rien n'est écrasé.
   Vérifié : 1 contre 20 → 20/20 ; 5 contre 12 → 12/12, noms inchangés.
   Limite : `_Flip1` est identique à `_Flip`, car Flip n'a pas de paramètre
   aléatoire.
5. ~~**`train.py` sur le dossier parent apprend une seule classe sans rien
   dire.**~~
   **✅ Réglé.** Nouvelle fonction `find_classes` : la classe est le nom du
   dossier qui contient les images, à n'importe quelle profondeur, et
   `split_dataset` recopie à plat dans `dst/<train|validation>/<classe>/`.
   Erreur propre si :
   - il y a moins de 2 classes ;
   - un dossier-classe est dans un autre (couvre le point 8) ;
   - deux dossiers portent le même nom.

   Vérifié : `small` et `small/Apple` → `Apple_healthy`, `Apple_rust`.
   `leaves` et `leaves/images` donnent les 8 classes, et le split de
   validation est **identique** à celui du zip actuel (1442/1442), donc la
   signature reste valable. Attention, `train.py leaves` sort dans
   `leaves_learnings/` : utiliser `leaves/images` ou `-dst images_learnings`.
6. ~~**`Transformation.py` sur un dossier ou un fichier corrompu affiche un
   traceback brut.**~~
   **✅ Réglé.**
   - `RuntimeError` est ajouté aux deux `except` de `main`.
   - `transform()` passe `str(source)` à `pcv.readimage`. Avec un `Path`,
     PlantCV levait un `TypeError` en construisant son propre message
     d'erreur, et ça plantait en mode `-src`.

   Vérifié :
   - un dossier ou un fichier corrompu → `trans Erreur : Failed to open …`,
     code de sortie 1 ;
   - une image corrompue dans `-src` → même message propre ;
   - les images valides marchent toujours.

   flake8 OK.
7. ~~**`predict.py` n'est pas exécutable.**~~
   **✅ Réglé.** `chmod +x scripts/predict.py` : git enregistre le passage de
   `100644` à `100755`. Avec le venv activé, `./predict.py -h` fonctionne.
   Les 5 scripts lancés en ligne de commande sont exécutables. `model.py` ne
   l'est pas, et n'a pas besoin de l'être : c'est un module.
8. **✅ Couvert par le point 5** (`train.py` refuse désormais).
   **Risque de fuite pendant la démo.** `Augmentation.py` sur une image du
   dataset crée `Apple_rust/augmented_directory/` à l'intérieur de la classe.
   `split_dataset` le traite comme une classe à part, donc une variante d'une
   image de train peut tomber en validation. À éviter avant un `train.py`.

## 🟡 Mineur

- `Augmentation.py -src` sans `-dst` écrit dans
  `augmented_dataset_directory`, alors que le sujet demande
  `augmented_directory`.
- `augmented_directory` est absent en local. Le sujet demande de le
  présenter à la correction.
- `Transformation.py -h` décrit encore « Augment an image or balance a
  dataset ».
- En mode `-src`, `Transformation.py` ne sauvegarde pas l'histogramme de
  couleurs (« save all the image transformations »).
- `Distribution.py` :
  - un `print(counts)` de debug traîne ;
  - il ne lit que les sous-dossiers directs (`leaves/` → « no image ») ;
  - les étiquettes longues sont coupées : ajouter `fig2.tight_layout()`.
- Le sujet dit « Only your programs and the signature.txt » : `README` et
  `requirements.txt` sont tolérés en général, `pyproject.toml`, `uv.lock` et
  `.python-version` sont discutables.
- Le modèle s'entraîne sur les images brutes, mais predict affiche le masque
  comme image transformée. C'est conforme au sujet, mais prépare
  l'explication.
