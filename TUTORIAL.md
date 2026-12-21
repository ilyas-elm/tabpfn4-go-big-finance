# Step-by-step guide: check the results yourself

You can check this study at three levels. Each one goes further than the one before it.

| Level | What you get | Time | Cost |
|---|---|---|---|
| 1. Rebuild the tables and plots | Every number and plot in the README, rebuilt from the saved results | a few minutes | free, no account |
| 2. Start again from the raw data | The data rebuilt from scratch and LightGBM trained again | a few hours | free (SAML-D needs a Kaggle account) |
| 3. Repeat the TabPFN-4 runs | New TabPFN-4 predictions from Prior Labs' service | a few days | a Prior Labs account and about 20 million tokens |

The times are from our laptop, an Apple M2 with 8 GB of memory. We tested every step on a Mac. Linux should work the same way, but we have not tried it. On Windows, use WSL; we have not tried that either.

## Before you start

You type every command below in a terminal. On a Mac, press Cmd+Space, type `Terminal` and press Enter. Paste one command at a time and press Enter after each one.

You need four things:

1. **Python 3.10 or newer.** Check with this command:

   ```bash
   python3 --version
   ```

   If it shows a lower number, or says the command was not found, install Python from [python.org](https://www.python.org/downloads/).

2. **git and make.** On a Mac, this command installs both, along with Apple's other command line tools:

   ```bash
   xcode-select --install
   ```

3. **On a Mac only, libomp,** which LightGBM needs. First install [Homebrew](https://brew.sh), then run:

   ```bash
   brew install libomp
   ```

4. **Free disk space.** Level 1 needs less than 1 GB. Level 2 needs about 6 GB more for the mortgage data and 2 GB more for SAML-D.

## Level 1: rebuild the tables and plots

This level needs no data download, no account and no API token.

Download the project:

```bash
git clone https://github.com/ilyas-elm/tabpfn4-go-big-finance.git
```

Go into its folder:

```bash
cd tabpfn4-go-big-finance
```

Rebuild everything:

```bash
make report
```

The first time, this creates a private Python environment in a folder called `.venv` and installs what the project needs into it. Nothing outside the project folder is changed. It then rebuilds the comparison tables in `results/`, the summary in `results/findings.md` and the plots in `plots/`, all from the saved results of every run. On our laptop it took about 4 minutes, plus a minute or two for the first install.

To see whether your rebuild matches ours, run:

```bash
git status
```

If it lists no changed files, every table and plot you rebuilt is identical to ours.

To run the project's automatic checks, which also compare every number in the README and appendix with the CSV file it came from:

```bash
make test
```

This took about a minute and a half.

## Level 2: start again from the raw data

First install the extra tools this level needs:

```bash
make setup
```

### Mortgages (HMDA)

```bash
make hmda-data
```

This downloads our copy of the public 2023 mortgage file from this project's GitHub release. The download is 624 MB and unzips to 4.3 GB. The step then checks that the file is exactly the one we used, through its SHA-256 fingerprint, and stops if it is not, so that our saved TabPFN-4 scores are never matched to different applications. Finally it builds the table the models read. With the download, it took about 2 minutes for us.

To train LightGBM again on both mortgage tasks, at all five sizes and with three seeds, run the next command. It takes several hours:

```bash
make hmda-lightgbm hmda-checks
```

When we tried this on a fresh download, LightGBM's scores at 100,000 and 1 million rows came out identical to the saved ones. Tuning LightGBM takes several hours more:

```bash
make hmda-tune
```

### Money laundering (SAML-D)

SAML-D is downloaded from Kaggle, so you need a free Kaggle account and an API token from your account settings. Save the token file as `~/.kaggle/kaggle.json`, or set `KAGGLE_USERNAME` and `KAGGLE_KEY` in the terminal. Then run:

```bash
make data shortcuts lightgbm checks
```

This downloads SAML-D and builds its features; together they take about 1.6 GB. It then checks for shortcuts in the data and trains LightGBM; the training takes about an hour. To rebuild the TabPFN-4 comparison for SAML-D, which `make report` cannot do without the data, run:

```bash
.venv/bin/python -m gobig.versus compare samld
```

## Level 3: repeat the TabPFN-4 runs

TabPFN-4 runs on Prior Labs' servers, so this level needs a Prior Labs account and API token, and it spends tokens. A run with 1 million rows or more costs about 2.4 to 2.5 million tokens. Prior Labs' default limits are 5 million tokens a day and 5 million a month. All eleven runs in this study were charged 19,800,587 tokens, spread over several days, and we asked Prior Labs to raise our monthly limit.

Each command asks for your token at a hidden prompt, unless it is already set as `TABPFN_TOKEN`. The token is not saved anywhere. Every command checks the price before it sends anything.

To see the prices without spending anything:

```bash
.venv/bin/python -m gobig.sweep check
```

A run is only made if its result file is not already in `results/runs`. So to repeat a run, delete its file there first.

**The first three mortgage-denial runs.** Delete `hmda_denial-denial-tabpfn-v4-n6996607-s0.json`, `hmda_denial-denial-tabpfn-v4-n1000000-s0.json` and `hmda_denial-denial-tabpfn-v4-n100000-s0.json` from `results/runs`, then run these one at a time, all rows first:

```bash
.venv/bin/python -m gobig.decisive full
```

```bash
.venv/bin/python -m gobig.decisive small --rows-not-reported-ok
```

```bash
.venv/bin/python -m gobig.decisive tiny
```

Together these three were charged 4,926,007 tokens when we ran them.

**The other eight runs:** interest rate and SAML-D at three sizes each, and the second mortgage-denial seed at two. Delete the files you want to repeat, then run:

```bash
.venv/bin/python -m gobig.sweep run
```

It makes every planned run that is missing, in a fixed order. It checks each price first and waits for the next day when the daily limit is reached. The SAML-D runs also need the SAML-D data from level 2.

## Every command at a glance

| Command | What it does | Needs |
|---|---|---|
| `make report` | Rebuilds the comparisons, findings and plots from the saved results | Python 3.10+ |
| `make test` | Runs the automatic checks on small made-up data, and checks the README's numbers | Python 3.10+ |
| `make setup` | Installs the extra tools for levels 2 and 3 | Python 3.10+ |
| `make hmda-data` | Downloads the mortgage file, checks it and builds the table | about 6 GB of disk |
| `make hmda-lightgbm hmda-checks` | Trains LightGBM again on both mortgage tasks | several hours |
| `make hmda-tune` | Tunes LightGBM for mortgage denial | several hours |
| `make data shortcuts lightgbm checks` | The same for SAML-D | a Kaggle account and its API token |
| `make all` | Levels 1 and 2 together, apart from the tests | all of the above |

None of the `make` commands spends tokens: they reuse the saved TabPFN-4 scores.
