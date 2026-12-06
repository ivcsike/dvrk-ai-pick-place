# Üzleti jogi nyelvi modell, nulláról

Egy kis, GPT-szerű nyelvi modell, amelyet teljesen nulláról tanítasz magyar
üzleti jogi szövegeken (Ptk., Ctv., Cstv., Szt., Mt. stb.), és egy BM25
kereső, amely a kérdéshez a releváns paragrafusokat adja a modell elé.

## Mit várj tőle (őszintén)

- A modell kb. 33 millió paraméteres. (Összehasonlításképp: a GPT-2 legkisebb változata
  124 millió, a mai nagy modellek több száz milliárd.)
- Megtanul magyarul és "jogászul" írni, és a kereső által adott paragrafusokból
  válaszolni. A válasz mellett mindig kiírja a forrás paragrafusokat.
- Nem fog érvelni, összetett jogi helyzetet mérlegelni, és tévedhet magabiztosan.
  **Nem jogi tanácsadás.** A forrásokat mindig ellenőrizd.
- A legtöbb "tudás" a keresőben van, nem a modellben. Ez szándékos, így működnek a
  valódi jogi asszisztensek is (RAG).

## A mappa felépítése

| Fájl | Mit csinál |
|---|---|
| `config.py` | Minden beállítás: jogszabálylista, modellméret, tanítási paraméterek |
| `00_gpu_ellenorzes.py` | Ellenőrzi, hogy a PyTorch látja-e a Radeon kártyát |
| `01_letoltes.py` | Letölti a jogszabályokat (és opcionálisan a magyar Wikipédiát) |
| `02_tisztitas.py` | Tisztítás, §-okra bontás, kérdés-válasz párok, keresőindex |
| `03_tokenizalo.py` | BPE tokenizáló tanítása, szöveg -> számok |
| `modell.py` | A transformer modell (figyelem, blokkok, generálás) |
| `04_eloretanitas.py` | Előtanítás: következő token jóslása |
| `05_finomhangolas.py` | Finomhangolás kérdés-válasz formátumra |
| `kereso.py` | BM25 kereső (szógyakoriság alapú) |
| `prompt.py` | A kérdés-válasz formátum és a válaszadó függvény |
| `06_kerdezz.py` | Kérdezz a modelltől |
| `07_kiertekeles.py` | Mérés: perplexitás, keresőpontosság, válaszminőség |

## 1. Előkészület (egyszer)

1. **Windows 11** kell (a ROCm PyTorch csak ezt támogatja).
2. **AMD driver:** AMD Software: Adrenalin Edition **26.2.2** vagy újabb.
3. **Python 3.12** (pontosan ez kell az AMD csomagjaihoz): https://www.python.org/downloads/
   Telepítéskor pipáld be az "Add python.exe to PATH" opciót.

## 2. Telepítés (CMD-ben, a mappában állva)

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip

pip install --no-cache-dir ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm-7.2.1.tar.gz

pip install --no-cache-dir ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl

pip install -r requirements.txt
python 00_gpu_ellenorzes.py
```

Ha a végén kiírja a kártyád nevét (AMD Radeon RX 9070 XT), minden rendben.
(Forrás: [AMD ROCm telepítési útmutató Windowsra](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html).
Ha közben újabb verzió jött ki, az ottani parancsokat használd.)

## 3. Futtatás, sorban

| Parancs | Mit csinál | Időtartam |
|---|---|---|
| `python 01_letoltes.py --wiki 500` | jogszabályok + 500 MB magyar Wikipédia | 20-40 perc |
| `python 02_tisztitas.py` | tisztítás, §-ok, kérdések, kereső | pár másodperc |
| `python 03_tokenizalo.py` | tokenizáló és tokenizálás | 5-15 perc |
| `python 04_eloretanitas.py --gyors` | rövid próba, fut-e a GPU-n | 1-2 perc |
| `python 04_eloretanitas.py` | az igazi előtanítás | nagyjából 1,5-3 óra |
| `python 05_finomhangolas.py` | kérdés-válasz finomhangolás | 30-60 perc |
| `python 07_kiertekeles.py` | mérés | pár perc |
| `python 06_kerdezz.py` | kérdezz! | |

Az időtartamok becslések; a pontos sebességet a tanítás kiírja (token/s).
Ha megszakad az előtanítás: `python 04_eloretanitas.py --folytat`.

Mit figyelj tanítás közben:
- A **veszteség** (loss) induláskor kb. 9,7 (= ln 16000, vagyis tippelés), és csökkennie kell.
- Ha a **val_jog** veszteség elkezd nőni, miközben a tanító csökken: túltanulás (bemagolás).
  Ilyenkor kevesebb lépés, nagyobb dropout vagy több adat segít.
- A **minta** szöveg az előtanítás során egyre értelmesebb lesz.

## Kísérletezési ötletek

- Nagyobb modell: `config.py`-ban `n_layer=12, n_embd=768` (~100M paraméter, kb. 3x lassabb).
  Ha elfogy a VRAM, csökkentsd a `batch_size`-t és növeld a `grad_accum`-ot.
- Több jogszabály: bővítsd a `JOGSZABALYOK` listát (az azonosító a njt.jog.gov.hu URL vége).
- Saját anyag: `.txt` fájlok az `adat/nyers/sajat/` mappába (pl. anonimizált bírósági döntések
  a birosag.hu-ról); saját, kézzel írt kérdés-válasz párok az `adat/nyers/sajat_qa.jsonl`-ba
  (`{"kerdes": "...", "valasz": "..."}` soronként). A kézzel írt párok érik a legtöbbet.

## Hibaelhárítás

- **`torch.cuda.is_available()` False:** driver verzió, Windows 11, Python 3.12 ellenőrzése;
  a venv aktív-e (`.venv\Scripts\activate`).
- **"FIGYELEM, alig van '§' a szövegben" a letöltésnél:** megváltozhatott a Jogszabálytár
  oldala. A mentett `.HIBA.html` fájlt küldd el, és igazítunk a kódon.
- **Elfogy a VRAM (out of memory):** `batch_size` felezése, `grad_accum` duplázása.
- **Lassú tanítás:** `config.py`-ban `compile=True` kipróbálható, de Windows/ROCm alatt
  valószínűleg nem működik.
