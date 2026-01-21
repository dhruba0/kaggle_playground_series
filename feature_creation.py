import pandas as pd
import numpy as np

def process_columns(cols, train, test):
    new_col_name = '_'.join(cols)
    train_col = train[list(cols)].astype(str).agg('_'.join, axis=1).astype('category')
    test_col = test[list(cols)].astype(str).agg('_'.join, axis=1).astype('category')
    return new_col_name, train_col, test_col

def feature_eng(df,original):
    podc_dict = {'Mystery Matters': 0, 'Joke Junction': 1, 'Study Sessions': 2, 'Digital Digest': 3, 'Mind & Body': 4, 'Fitness First': 5, 'Criminal Minds': 6, 'News Roundup': 7, 
                 'Daily Digest': 8, 'Music Matters': 9, 'Sports Central': 10, 'Melody Mix': 11, 'Game Day': 12, 'Gadget Geek': 13, 'Global News': 14, 'Tech Talks': 15, 'Sport Spot': 16, 
                 'Funny Folks': 17, 'Sports Weekly': 18, 'Business Briefs': 19, 'Tech Trends': 20, 'Innovators': 21, 'Health Hour': 22, 'Comedy Corner': 23, 'Sound Waves': 24, 'Brain Boost': 25,
                 "Athlete's Arena": 26, 'Wellness Wave': 27, 'Style Guide': 28, 'World Watch': 29, 'Humor Hub': 30, 'Money Matters': 31, 'Healthy Living': 32, 'Home & Living': 33, 'Educational Nuggets': 34, 
                 'Market Masters': 35, 'Learning Lab': 36, 'Lifestyle Lounge': 37, 'Crime Chronicles': 38, 'Detective Diaries': 39, 'Life Lessons': 40, 'Current Affairs': 41, 'Finance Focus': 42, 'Laugh Line': 43, 
                 'True Crime Stories': 44, 'Business Insights': 45, 'Fashion Forward': 46, 'Tune Time': 47}
    
    genr_dict = {'True Crime': 0, 'Comedy': 1, 'Education': 2, 'Technology': 3, 'Health': 4, 'News': 5, 'Music': 6, 'Sports': 7, 'Business': 8, 'Lifestyle': 9}
    week_dict = {'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3, 'Friday': 4, 'Saturday': 5, 'Sunday': 6}
    time_dict = {'Morning': 0, 'Afternoon': 1, 'Evening': 2, 'Night': 3}
    sent_dict = {'Negative': 0, 'Neutral': 1, 'Positive': 2}
    
    df['Episode_Num'] = df['Episode_Title'].str[8:].astype('category')
    
    df['Genre'] = df['Genre'].replace(genr_dict)
    df['Podcast_Name'] = df['Podcast_Name'].replace(podc_dict)
    df['Publication_Day'] = df['Publication_Day'].replace(week_dict)
    df['Publication_Time'] = df['Publication_Time'].replace(time_dict)
    df['Episode_Sentiment'] = df['Episode_Sentiment'].replace(sent_dict)
    
    df['Genre'] = df['Genre'].astype('category')
    df['Podcast_Name'] = df['Podcast_Name'].astype('category')
    df['Publication_Day'] = df['Publication_Day'].astype('category')
    df['Publication_Time'] = df['Publication_Time'].astype('category')
    df['Episode_Sentiment'] = df['Episode_Sentiment'].astype('category')
    
    df['Episode_Length_minutes_missing']=df['Episode_Length_minutes'].isna().astype(int)
    df['Guest_Popularity_percentage_missing'] = df['Guest_Popularity_percentage'].isna().astype(int)

    df = df[df['Number_of_Ads'].isna() == False]

    df['Guest_outlier'] = (df['Guest_Popularity_percentage'] > 100).astype(int)
    df['Host_outlier'] = (df['Host_Popularity_percentage'] > 100).astype(int)
    df['Episode_Length_outlier'] = (df['Episode_Length_minutes'] >= 150).astype(int)
    df['Ads_outlier'] =(df['Number_of_Ads'] > 10).astype(int)

    df.loc[df['Guest_Popularity_percentage'] > 100, 'Guest_Popularity_percentage'] = np.nan
    df.loc[df['Host_Popularity_percentage'] > 100, 'Host_Popularity_percentage'] = np.nan
    df.loc[df['Episode_Length_minutes'] >= 150, 'Episode_Length_minutes'] = np.nan
    df.loc[df['Number_of_Ads'] > 100, 'Guest_Popularity_percentage'] = np.nan

    df['weekend'] = df['Publication_Day'].isin([5,6]).astype(int)
    df['host_guest_pop'] = (df['Host_Popularity_percentage']+ df['Guest_Popularity_percentage'])/2

    df["Ads_per_minute"] = (df["Number_of_Ads"] / (1+df["Episode_Length_minutes"]) ).astype('float64')
    df['Has_Ads'] = df['Number_of_Ads'].apply(lambda x: 1 if x > 0 else 0).astype(int)
    df['Is_Long_Episode'] = ((df['Episode_Length_minutes'] > 60) & (df['Episode_Length_minutes'] <= 90)).astype(int)
    df['Is_High_Host_Popularity'] = ((df['Host_Popularity_percentage'] > 70) & (df['Host_Popularity_percentage'] <= 90)).astype(int)
    df['Is_High_Guest_Popularity'] = ((df['Guest_Popularity_percentage'] > 70) & (df['Guest_Popularity_percentage'] <= 70)).astype(int)

    df['Is_Very_Long_Episode'] = (df['Episode_Length_minutes'] > 90).astype(int)
    df['Is_Very_High_Host_Popularity'] = (df['Host_Popularity_percentage'] > 90).astype(int)
    df['Is_Very_High_Guest_Popularity'] = (df['Guest_Popularity_percentage'] > 90).astype(int) 

    df['Length_Category'] = pd.qcut(df['Episode_Length_minutes'], q=20, labels=False, duplicates='drop')
    df['Host_Category'] = pd.qcut(df['Host_Popularity_percentage'], q=20, labels=False, duplicates='drop')
    df['Guest_Category'] = pd.qcut(df['Guest_Popularity_percentage'], q=20, labels=False, duplicates='drop')

    return df


