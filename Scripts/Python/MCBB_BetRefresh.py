##### Refreshing MCBB Bets csv #####
### when VoP is run, I make a csv of the games with the top 25 highest projected win probabilities and test out what would happen if I bet on those games
### but kalshi doesn't seem to run anything for games more than 2-3 days out, so I'll run this script around wednesday or thursday or so to get the top 25 games for the rest of the week afterwards
### hopefully I can find a way to do this without actually connecting to the CBBD API, minimizing my API hits so I never hit the limit of the free tier

##### importing libraries, reading in initial projections df #####
import cbbd
import polars as pl
import os
import numpy as np
from dotenv import load_dotenv
from datetime import date, datetime, timedelta

### loading environmental variables (API token, so it's not directly printed in the code for security)
load_dotenv()

### reading in previous projections
### Today's date
today_dt = datetime.now()
if today_dt.month >= 5:
    ### for preseason ratings and ratings from November-December of current season
    cbb_season = today_dt.year
    cbb_season_str = str(today_dt.year) + "/" + str(today_dt.year + 1)
else:
    ### for VoA ratings being made after January
    cbb_season = today_dt.year - 1
    cbb_season_str = str(today_dt.year - 1) + "/" + str(today_dt.year)
### creating string of date combined together so I can identify unique projections compiled during the course of a season
if today_dt.month >= 10:
    datestring = str(today_dt.year) + str(today_dt.year + 1)
else:
    datestring = str(today_dt.year - 1 ) + str(today_dt.year) #+ str(today_dt.month) + str(today_dt.day)

### storing which iteration of the VoA this is for the season
# voa_num = input("Which release of the VoA most recently happened for this season? ")
### reading in VoP
## should contain all projections for the whole season
VoP_df = pl.read_parquet(os.path.join(os.getcwd(), 'Data', 'VoA' + str(cbb_season), 'Projections', 'MCBBVoA' + datestring + 'GameProjections.parquet'))

### filtering VoP so only top 25 most likely projected wins are included out of future games
NewBets_df = VoP_df.filter(
    pl.col('start_date') > today_dt).filter(
        (pl.col('start_date') < (today_dt + timedelta(days = 2)))).sort(
            pl.col('win_prob'), descending = True
            ).head(25).sort(
                pl.col('start_date'), descending = False
                ).select(
                    ['start_date', 'home_team', 'home_rating', 'away_team', 'away_rating', 'proj_margin', 'proj_winner', 'win_prob']
                    )
    
NewBets_df.write_csv(os.path.join(
    os.getcwd(),
    "Data",
    "Bets",
    "MCBBTop25ProjGames.csv"
    ))