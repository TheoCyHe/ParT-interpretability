# Data locations for cluster jobs. Copy to ~/.config/jetsae/env.sh and edit; every job
# script sources it (see the README). Do not commit the copy.
export JETSAE_DATA="$HOME/jetsae_data"                 # raw data, runs, SAE weights
export JETSAE_SCRATCH="/path/to/your/scratch/jetsae"   # regenerable caches (large; scratch storage)
