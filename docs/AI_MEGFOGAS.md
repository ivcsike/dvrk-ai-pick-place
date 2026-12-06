# AI bővítés 1: tanult megfogás-felismerő

## Mi változott és miért

A `grasp_logic.py` állapotgépe (nyitva volt → zár → `GRASPED`) **nem változott**. Egyetlen kérdést lehet most kétféleképpen eldönteni:

> *„A tárgy a csipesz pofái között van-e, vagyis ha most zárom, megfogom-e?”*

| Mód | Ki dönt | Hogyan |
|---|---|---|
| `rule` (alap) | kézzel írt szabály | a tárgy 8 mm-en belül van-e a TCP-től (gömb) |
| `learned` | **neurális háló (MLP)** | példákból tanulta meg, hol van a határ |

Ez a `GraspableObject.in_grasp_zone()` metódusban van, a többi kód ezt hívja.

## Honnan tudja a modell, mi a „jó megfogás”? (a címkék)

A szimulátorban nincs fizika, ezért a „valóságot” a `grasp_oracle.py` adja meg, egy egyszerűsített csipesz-geometriával. A pofák nem gömb alakban fognak:

- **x irányban** nyílnak a pofák: itt ±5 mm a tűrés,
- **y irányban** a pofák vastagsága számít: itt csak ±3 mm,
- **z irányban** a pofák a hegytől felfelé nyúlnak: a tárgy közepe legfeljebb 2 mm-rel lehet a hegy alatt, és legfeljebb 6 mm-rel felette.

A futó rendszer ezt **nem ismeri**. Csak a tanító adatok címkézésére használjuk. Valódi robotnál a címke a kísérlet eredménye lenne: felemeléskor jött-e a tárgy.

A modell a **zajos mért** pozíciót kapja (0,5 mm szórás), a címke viszont a valódi pozícióból jön. Ezt kell megtanulnia: a mért adatból kitalálni a valódi eredményt.

## A folyamat

```
grasp_oracle.generate_dataset()   60 000 véletlen megfogási kísérlet
        │  X = tárgy − mért TCP (3 szám), y = sikerült-e (0/1)
        ▼
train_grasp_model.py              StandardScaler + MLPClassifier(32, 32)  [scikit-learn]
        │  kiértékelés külön teszt adaton
        ▼
models/grasp_model.npz            a háló súlyai (mátrixok)
        ▼
learned_grasp.GraspClassifier     futtatás csak numpy-val (mátrixszorzás + ReLU + szigmoid)
        ▼
marker_server  →  GraspableObject.in_grasp_zone()
```

## Eredmény (15 000 teszt kísérlet, amit a modell nem látott)

| | pontosság | hamis megfogás | elszalasztott |
|---|---|---|---|
| kézzel írt szabály | 79,1% | 22,3% | 0,3% |
| **tanult modell (MLP)** | **98,1%** | **0,8%** | 18,4% |
| elméleti maximum* | 98,2% | 1,0% | 14,0% |

\* A pontos geometria, de a zajos mérésre alkalmazva. Zajos adatból ennél jobbat semmi sem érhet el.

- **hamis megfogás:** azt hitte, megfogta, pedig nem. A szabály főleg ezt rontja el, mert a gömbje túl nagy.
- **elszalasztott:** megfogta volna, de nem ismerte fel. Ez a határ közelében a zaj miatt elkerülhetetlen.

Az ábra: `models/grasp_model.png` (zöld: modell, fekete szaggatott: valóság, piros: szabály).

## Futtatás

```bash
# a tanításhoz kell (a futó node-oknak nem)
sudo apt install python3-sklearn python3-matplotlib

cd ~/ros2_ws/src/dvrk_marker_project/dvrk_interactive_marker
python3 -m dvrk_interactive_marker.train_grasp_model     # kb. fél perc
python3 -m pytest test/ -v                                # 27 teszt

cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch dvrk_interactive_marker dvrk_marker.launch.py sim:=fake
```

Módváltás: jobb klikk a gömbön → *Megfogás mód váltása (szabály / tanult)*. A gömb felirata mutatja az aktuális módot. Induláskor is beállítható: `grasp_mode: learned` a `params.yaml`-ban.

## Bemutató: ahol a kettő eltér

A `params.yaml`-ban a `psm_pick_place` alatt állítsd be: `pick_offset: [0.0, 0.0, 0.006]`. Ezzel a robot 6 mm-rel a tárgy **fölött** zárja a csipeszt (mintha kalibrációs hiba lenne).

- **szabály mód:** a 6 mm < 8 mm, ezért „megfogottnak” veszi, és elviszi a tárgyat. Ez hibás, a valóságban a pofák a tárgy fölött záródnának össze.
- **tanult mód:** felismeri, hogy ez nem megfogás, és a tárgy a helyén marad.

Ugyanezt a `test_pick_too_high_rule_grasps_but_learned_does_not` teszt is ellenőrzi.

## Valószínű kérdések

**Miért MLP, és miért nem elég a logisztikus regresszió?** A logisztikus regresszió csak egy síkkal tudja kettévágni a teret. A jó megfogások tartománya viszont egy doboz (6 sík), ehhez nemlineáris modell kell.

**Miért kell StandardScaler?** A bemenetek méterben vannak (0,001 körüli számok). A normalizálás után mindhárom nagyjából 0 közepű és 1 szórású lesz, így a háló gyorsabban és stabilabban tanul.

**Miért nem töltjük be a scikit-learn modellt pickle-lel?** A futó node-nak így nem kell a scikit-learn, és nincs verzióprobléma. A háló futtatása néhány sor numpy (`learned_grasp.py`), és a tanító szkript ellenőrzi, hogy ugyanazt adja, mint a scikit-learn.

**Mi a `sim_core.py`?** A fake PSM mozgása és a teljes pick & place ROS nélkül. A ROS-os `fake_psm` node is ezt hívja, így a tesztek, a tanítás és később az RL környezet ugyanazt a szimulációt használja.

**Korlát:** a fake PSM-ben a csipesz orientációja fix, ezért a modell bemenete a bázis koordináta-rendszerben van. Forgó csipesznél a relatív vektort előbb a csipesz koordináta-rendszerébe kellene átforgatni.
