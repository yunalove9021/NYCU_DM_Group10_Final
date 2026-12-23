# Clear error cases in the test set

Picked by hand from the 373 test tweets that at least one system gets wrong (`results/part10/all_cases.csv`). "Clear" means a reader can see the right answer from the tweet plus common knowledge. The last column is our reading, not an explanation from the models. Our system is BERTweet + Gemini with the band 0.05–0.95.

## Both systems miss the sarcasm (4 of 16)

| Id | Tweet | BERTweet | Why it is clear |
| --- | --- | --- | --- |
| 1281 | Birds are not real and you cannot tell me otherwise. | 0.50 | Birds are obviously real; also a known joke conspiracy theory |
| 328 | "Does Salah want to score today, even my grand mother could have scored that open goal!" | 0.44 | An open goal is the easiest chance, and Salah is a top scorer |
| 1317 | I think pigs will fly before people start pulling their fingers out at work! | 0.71 | "Pigs will fly" means it will never happen |
| 339 | I was waiting at the bus stop when the driver pulled up and said you waiting for a bus? I said no mate im waiting for a plane. He drove off. | 0.17 | Nobody waits for a plane at a bus stop |

## Both systems flag a sincere tweet (23 of 184)

| Id | Tweet | BERTweet | Why it is clear |
| --- | --- | --- | --- |
| 802 | That isn’t one of your shots is it mate!? | 0.83 | Friendly question about a photo |
| 1130 | Oh goodness we are a bit thin aren’t we 😳 | 0.98 | Plain worry about a thin squad |
| 1117 | Got the ball, never a pen. | 0.27 | Plain argument about a penalty |
| 76 | Decided to go to birdwatching place today despite terror in face of Omicron (1 person can infect 500 in a room). Decided to accept fate rather than go on hiding away. | 0.06 | Explains a real choice about Covid risk |
| 417 | Volunteering my time tonight to fix up the punters of Leeds this evening. This should be an interesting shift 😅 | 0.86 | Says what they are doing tonight |
| 522 | I have a cold. Definitely a cold but I feel Rotten and should be photographing a wedding tomorrow (which I also hate doing) Joy | 0.20 | Describes being ill |
| 566 | Awwwwww man my teeeeeeeth!!! Mouths be elastic banned shut!! Help | 0.07 | Complains about new braces |
| 572 | Sound advice but nearly all of our customers have paid deposits for the next 2 weeks, they’re not going to cancel their nights out. | 0.09 | Explains a business problem |
| 609 | This conversation must be driven by the 94%. The 6% have been pushing for change. | 0.07 | States an opinion |
| 626 | The best thing about being in business is not having to report to anyone to make decisions. | 0.29 | States an opinion |
| 671 | Such a coincidence that two of my favourite songs have the number 17 in | 0.28 | Notes a coincidence |
| 681 | Slightly worried that the police think that potential crimes need not be investigated after a certain length of time. | 0.05 | States a worry |
| 762 | Improving rail infrastructure north of Perth would improve matters significantly. Any fixed timetable to provide double track I wonder? | 0.92 | Practical point about railways |
| 1045 | I have lived with my housemate for a few months now and all I ever hear him playing is Adele and Bond themes. I've clearly had an impression. | 0.06 | Short story about a housemate |
| 1096 | i am not pleased to find that my fragile delivery was left on my doorstep in the rain today, instead of being left in my safe place. | 0.82 | Direct complaint about a delivery |
| 1114 | Not to be a spelling nerd but please check your spelling before posting. | 0.29 | Polite request |
| 1154 | That does surprise me. I do not think it is something I have heard of before. | 0.35 | Says they are surprised |
| 1180 | I’m really worried Boris will lock us down again after Christmas and I won’t be able to go to Poland :/ | 0.14 | States a worry |
| 1266 | 3 points for the whites and a curry for tea... Happy Days 😍 | 0.08 | Happy about a win and a curry |
| 1267 | Is this the best Strictly semi final EVER?!?!? | 0.25 | Excited question about a TV show |
| 1310 | If you don't have a PHD in immunology then you probably aren't qualified to comment on the effectiveness of the vaccine. | 0.20 | States an opinion |
| 1298 | Change of tactic-go to bed early and get up early seems to have worked for Th'Ashes on day 3 | 0.94 | Overnight Ashes play; slept early and was happy with day 3 |
| 478 | Steve Harmison could easily take on 98% of all Australians who wanted some, as long as it was in a car park, sripped to the waist in Northumberland. | 0.26 | Playful praise of a former England bowler |

## Our system misses the sarcasm, Gemini gets it (34 of 47)

| Id | Tweet | BERTweet | Why it is clear |
| --- | --- | --- | --- |
| 738 | Politicians are so honest it melts my heart | 0.01 | Politicians are not known for honesty |
| 723 | I live for the great British weather! | 0.04 | British weather is known to be bad |
| 21 | Max Verstappen is such a clean driver, he never makes dirty moves when racing. | 0.03 | Verstappen is known for aggressive racing |
| 35 | Boris looked so statesman-like in that public address | 0.02 | Mocks Boris Johnson's address |
| 1128 | Boris Johnson is not a clown. The conservative party is not corrupt. | 0.04 | Says the opposite of a common criticism |
| 1384 | I think Boris Johnson deserves his parties after the great job he does for the country these past few years | 0.02 | The Downing Street parties broke lockdown rules |
| 1331 | Ah, we really needed that vaccine booster address from Boris Johnson, and it wasn't ANYTHING to do with getting the media to report on something else other than the Downing Street Christmas parties. | 0.03 | Capital letters: it was a distraction from the parties |
| 765 | I would like to offer my complete support for the new rules as they have obviously supported the public by sticking to them at all times | 0.02 | The government broke its own rules |
| 391 | Really impressed with the clear and unified messages coming from the government re Omicron and socialising over xmas!! | 0.04 | The Covid messages were unclear |
| 400 | So big BJ threw an Xmas party in lockdown while nan spent it on her own, oh well I'm sure she had a great time anyway. | 0.03 | Nan was alone while he had a party |
| 56 | It makes me feel a lot safer knowing the MET Police don't investigate crimes after they happen. | 0.04 | Not investigating crimes does not make anyone safer |
| 169 | I really haven't a clue why people think GP's aren't working when you look at all the supportive news headlines around! | 0.01 | The headlines were hostile to GPs |
| 1119 | Everton are doing really well at the minute! Really happy with their efforts | 0.01 | Everton were in poor form |
| 367 | Anthony Taylor is such a fair referee, I wish he was put in charge of more chelsea matches | 0.02 | Chelsea fans dislike this referee |
| 389 | can’t believe the covid vaccine made me lose a limb. i thought being tracked was the only side effect | 0.03 | Vaccines do not remove limbs |
| 669 | Vaccine mandates are obviously great things for the good of the people, cause nothing bad has ever happened by forcing people into things. | 0.01 | "Nothing bad has ever happened" is plainly untrue |
| 1204 | The omicron variant has decided to give us all a wonderful gift for Christmas. For that one day it has chosen to not be spread between people at all. This gift will make me feel a lot better about being around loved ones who still refuse to get the vaccine or to wear a mask at the very least. | 0.01 | A virus does not take Christmas off |
| 1292 | So hard to book a jab, turn up, be jabbed, wait a bit and then get on with your life. Why bother? | 0.03 | Lists easy steps, then calls them hard |
| 1345 | Climate change isn't real. How could it be with us having the most hurricanes in recorded history, deadly tornados, and wildfires 🙄 | 0.02 | Lists evidence for climate change while denying it |
| 1399 | The fact that people still don't get that you need to distance, wear a mask, and generally pay attention to your hygiene this far into a pandemic gives me great confidence in the future of humanity. | 0.03 | Bad behaviour does not give confidence |
| 1160 | oh great, we have to wear masks and constant tests to protect our loved ones and others around us. being a human is so hard | 0.02 | Wearing a mask is not hard |
| 436 | to all the anti-vaxxers out there, may you live every day as if it is your last... and improve the gene-pool. | 0.02 | A wish that is really an insult |
| 126 | There are a bazillion things to do in my small town of Wadsworth. One thing you can do is ride horses on the moon and sing songs with Abe Lincoln in the bar. On top of that, I recommend eating a hundred gallons of ice cream at any local ice cream shop downtown. Some of the flavors that they have are out of this world! Additionally in the winter, I like to go over to a place called kill hill next to the main highway. The hill is up extremely high, you can see the whole world from there! It has to be at least a million feet tall! | 0.01 | Riding horses on the moon with Abe Lincoln |
| 488 | I went to the best restaurant today for dinner. It was absolutely amazing. My steak was cold and the fries were rock solid. I expected my food to be mouth watering and it sure was when I had to wash each bite down with my drink. | 0.01 | Cold steak and rock-solid fries are not amazing |
| 760 | I just love going out in the rain. It is so nice going to the park when it is pouring with rain. It is so cool to get mud in your hair and your socks drenched. I love it. | 0.01 | Nobody loves mud in their hair |
| 812 | My sisters kid, when we were playing in the living room, told me that I look like ghoul due to my baggy eyes. I love children so much, they make me feel so appreciated and loved, always say the kindest things! | 0.01 | Being called a ghoul is not kind |
| 884 | I love working in the office instead of home. I wish they did a wax melt of Bob's BO so that I could smell it at home too. | 0.03 | Nobody wants to smell a colleague at home |
| 931 | Hi John, thank you SO MUCH :-) for the text last night. ordering (!) me back to work off holiday for this morning as someone else is sick. Sooooo Sorry :-( that I am in Beijing with an 8 hours time difference and couldn't make it! I'll try harder next time......... | 0.02 | Asked to work while in Beijing |
| 779 | You were given the option to be born into a more financially stable family at conception, but chose not to avail yourself of the opportunity provided; perhaps you should now take personal responsibility for that decision, and deal with the consequences?' 🎩 | 0.04 | Nobody chooses the family they are born into |
| 1311 | The new intel UHD gpu is so powerful! Think of all the atari and nes games we could run at 4k 30FPS! Wow! | 0.02 | Atari games do not need a powerful GPU |
| 1350 | Having a really busy day, might only manage the one box set today | 0.02 | One box set is not a busy day |
| 1351 | I've just had the BEST day ever sorting out my referencing and annotations (-,-)...zzzZZZ | 0.02 | "Best day ever" followed by zzzZZZ |
| 1138 | Weathers wonderful today! 🌂🌂🌂 | 0.02 | "Wonderful" weather with umbrellas |
| 202 | Another gorgeous day in sunny Accrington! | 0.02 | Accrington is known for wet weather |

## Our system flags a sincere tweet, Gemini does not (7 of 21)

| Id | Tweet | BERTweet | Why it is clear |
| --- | --- | --- | --- |
| 1163 | Leicester vs Newcastle tomorrow will be fun | 0.95 | Looks forward to a match |
| 503 | 2 hours remain! £191 prize pot so far, can we tip it over £200???? | 0.96 | Prize pot announcement |
| 32 | Check out the tweet below for a pic of a bauble. Is it acceptable? | 0.96 | Asks for opinions on a photo |
| 10 | This does not surprise me! Kat is a PR queen 👑💕🌟👏🏻 | 0.98 | Praise with hearts |
| 575 | hello @dwp, i am upset because i have to choose between affording bills and food because you lowered payments that were already low | 0.99 | Direct complaint about payments |
| 508 | My anger management skills are being tested recently | 0.97 | States a feeling |
| 1230 | Dominic Raab is a fucking clown. Pretty sure crimes have to happen to be able to investigate them, rather than be imaginary possibilities | 0.97 | Open insult, no hidden meaning |

## Gemini flags a sincere tweet, our system does not (27 of 103)

| Id | Tweet | BERTweet | Why it is clear |
| --- | --- | --- | --- |
| 1271 | I don't mind getting up at 5am for work. As long as customers are not stressed I quite enjoy it. | 0.01 | Says they enjoy the work |
| 1184 | So looking forward to our training event today | 0.02 | Looks forward to an event |
| 306 | One thing you can't deny is that this rovers team don't give up... What a game to miss 😩 | 0.01 | Praise for a team |
| 675 | This is the most invested I’ve been in buying a Leeds fest ticket I actually woke up early cos I’m desperate | 0.01 | Excited about a ticket |
| 259 | In other news I'm excited to get the last wee bits of my Christmas shopping tonight 🥰 | 0.01 | Looks forward to shopping |
| 360 | This is just unbelievable. You hear 70 people died in a tornado in the USA in 2021 and wonder how and then you see this… | 0.01 | Reacts to a disaster |
| 700 | I often dream about making my life better, by eating healthy, drinking water and exercising. | 0.01 | Describes a wish |
| 1370 | So sad not to have the meeting. Was looking forward to catching up with everyone! | 0.01 | Sorry a meeting was cancelled |
| 553 | Tomorrow night I have a Christmas party with my slimming group cannot wait for it | 0.01 | Looks forward to a party |
| 912 | This gets me buzzing for next Thursday, aw I can’t wait 🤩🤩 | 0.01 | Excited |
| 814 | And I’m on the January course, Catherine. Can’t wait! | 0.02 | Looks forward to a course |
| 668 | Another takeover but can see why this makes sense and gives financial stability to one of the platform newcomers. And not PE this time 🤣 | 0.02 | Comment on a takeover |
| 125 | Respectable draw & good performance in France, Resting some key players & extra minutes in tank for some , looking forward to the Draw on Monday 😉🔴⚪️🔵 | 0.02 | Match summary |
| 1026 | Root gonna have to go close to 1000 in the series for us to compete…but he’s capable of it. Nice to see a game! | 0.02 | Match comment |
| 680 | This is INCREDIBLE! I’m on it now and….wow. | 0.02 | Impressed |
| 1232 | I think something very special is happening under Tim Harris. Promotion becoming a real possibility. | 0.02 | Hopeful about promotion |
| 1320 | All I want for Christmas is a booster jab. | 0.02 | Wants a booster jab |
| 1099 | Tyrone Mings best player on that pitch today | 0.02 | Praise for a player |
| 1222 | john mcginn is such a good player 😭 | 0.01 | Praise for a player |
| 133 | you know it’s Christmas when the video comes out, brilliant again, well done 🎄 | 0.04 | Praise for a video |
| 745 | Great day out for cote keeping coney hill without points, great shift by the whole squad 0-43 | 0.04 | Praise for a team |
| 217 | 2 races and a hotel booked. Suppose its time to start training better and eating cleaner. | 0.04 | States a plan |
| 1199 | I think our cat has separation anxiety. | 0.04 | Remark about a cat |
| 1295 | I would not like to be wearing shorts today or be on the beach for that matter. | 0.04 | Remark about cold weather |
| 1304 | Crowd here 254 I think : best for years I think | 0.03 | Reports a crowd size |
| 1261 | I can’t wait to spend Christmas with the family. Maybe one year I’ll have a boyfriend to keep everyone quiet 🤣 | 0.02 | Looks forward to Christmas |
| 951 | Just logged onto Ticketmaster, leaving it running on the background as the timer counts down... | 0.03 | Says what they are doing |

## Gemini misses the sarcasm, our system gets it (1 of 2)

| Id | Tweet | BERTweet | Why it is clear |
| --- | --- | --- | --- |
| 399 | So the Lions fans think winning one game will change anything? Sure, and I have a bridge to sell you. :) | 0.99 | "I have a bridge to sell you" means "you are being fooled" |
