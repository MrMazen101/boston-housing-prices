# Boston Housing Prices

![tests](https://github.com/MrMazen101/boston-housing-prices/actions/workflows/tests.yml/badge.svg)

A decision tree that estimates a home's price from its number of rooms, the neighbourhood's poverty level
and the students per teacher in local schools. The app also shows how far to trust the estimate.

![The estimate changes with rooms, poverty level and class size](docs/demo.gif)

## Results

| Test on unseen homes | R² | Average error |
|---|---|---|
| One random split | 0.84 | $45,179 |
| **Average of 20 random splits** | **0.79** | **$55,082** |

There are only 489 homes, so a single split can be lucky. Across the 20 splits, R² ranged from 0.68 to
0.86, and the average is the fairer number.

**Why the tree stops at depth 4.** Deeper trees keep getting better on homes they have seen and worse on
homes they have not:

![Training and validation score by tree depth](docs/tree_depth.png)

## Run it

```bash
pip install -r requirements.txt
python model.py        # print the results above
streamlit run app.py   # try it in the browser
```

Tests: `pip install pytest`, then `python -m pytest`.

## Limits

The homes are from 1970s Boston, with prices scaled up for inflation. This is a learning project, not a
tool for valuing a real home.

## Credits

Grew out of the *Predicting Boston Housing Prices* exercise in the Udacity Machine Learning Engineer
Nanodegree, which also provided this three-column version of the data. The original data is from Harrison
and Rubinfeld (1978).
