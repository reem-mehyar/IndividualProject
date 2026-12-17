# when installing or updating pkg 
python -m pip freeze > requirements-lock.txt

## This document serves as a tracker for parameters and settings in the Meng replication that have either been deliberately modified, assumed, or are consistent with Meng's original experimental design. Acceptance criteria for the results of the Meng replication are also defined here, with each criterion along with it's result labeled either 'met' or 'not met'.  



**MENG REPLICATION**

### Assumed Parameters

`ba_m`: the median number of followers for an average US twitter user is 25 ([Pew Research Center, 2019](https://www.pewresearch.org/short-reads/2019/04/24/key-takeaways-from-our-new-study-of-how-americans-use-twitter)) 


`Entropy`: Num of bins (n) not specified for opinion entropy metric. 10 bins assumed. Log base also not specified for Shannon entropy. Natural log assumed.

`Polarization`: Meng defines opinion polarization as the "extent of deviation from consensus [measured] by computing the standard deviation from the baseline." However, no mathematical formula is given, nor is the baseline defined. For the replication, polarization (P) measures how far human opinions deviate from the baseline 0.5 using the *root mean squared definiton*:

$$
P = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(x_i - 0.5)^2}
$$

Where a higher P represents opinions being further from 0.5, and a lower P being closer to neutrality.


`Tendency`: Defined as directional bias relative to a  neutral baseline, which is not defined. Baseline 0.5 and a signed difference are assumed, and tendency is defined in the implementation as: 

$$
T = \frac{1}{N}\sum_{i=1}^{N}x_i - 0.5
$$

Where a positive T indicates more opinions lean towards supportive, and a negative T indicates more opinions are anti-topic. 


`bot_connections`: This number was tested on values of 10 and 20 (half the mean human degree and same as mean human degree). Decision to keep bot connectoins at 10 since bots have less connecitvity than humans on avg. H2BR halved as bot connections did (20 degrees = 0.8 h2br, 10 = 0.4 h2br)

### Other assumptions

Meng divides human opinions into either support or opposition to a specific topic. It is unclear how exactly opinions are assigned to either category, so 0.5 is assumed to be the dividing point, with opinions below 0.5 opposing and above supporting. 





### Achieved Results vs Meng

tendency and polarization seem to roughly match, entropys overall trend is the same however big magnitude diff. 

