# kaggle_playground_series -01 Podcast Listening Time

#The task it to predict listening time of a podcast episode based on the following features:

Podcast_Name: Names of popular podcasts.
Episode_Title: Titles of the podcast episodes.
Episode_Length: Length of the episode in minutes.
Genre: Genre of the podcast episode.
Host_Popularity: A score indicating the popularity of the host.
Publication_Day: Day of the week the episode was published.
Publication_Time: Time of the day the episode was published.
Guest_Popularity: A score indicating the popularity of the guest (if any).
Number_of_Ads: Number of advertisements within the episode.
Episode_Sentiment: Sentiment of the episode's content.
Listening_Time: The actual average listening duration (target variable).

#Modelling Pipeline:

20 fold outer cross validation -> 7 fold target encoding for the interaction features ->
xgboost + Lgbm -> Ridge(stacker)

#Run the pipeline

Run python3 run_pipeline.py






