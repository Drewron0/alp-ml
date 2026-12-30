# HealthCost Guard annual charge target

Estimate the expected total amount providers charged for care one eligible person received in a calendar year, expressed in constant 2015 US dollars. The outcome is the MEPS full-year consolidated person-level total charge field `TOTTCHyy`. It covers MEPS service categories with established charges and excludes prescribed medicines. It measures billed amounts before discounts and payments. Premiums, insurer reimbursements and personal out-of-pocket spending are different outcomes. MEPS can impute missing charges. Retain published zero charges and the full upper tail.

Use the six columns `age, sex, bmi, children, smoker, region` as predictors and `charges` as the numeric response. Inputs describe the same survey year as the outcome. This supports retrospective profile estimates. A prospective forecast would need predictors known before the forecast year.

## Cohort and split

Use the same observable population as the 2015 external diagnostic. Include ages 18–64 at year end, reported BMI 16–53 inclusive, recorded binary survey sex and current-smoking response, a positive full-year person weight and a valid nonnegative charge. Require private policyholder status in every month, Northeast residence and a one-person family at all three round observations and year end. Set `children=0` as a proxy for dependent children. The file does not establish whether a person covered children outside their reporting unit. These data cannot estimate differences between regions or by number of children.

| Data | Purpose | MEPS panels | People | Zero charges | Median | Maximum |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [2011.csv](2011.csv) | Development training | 15–16 | 157 | 17 | $1,904.17 | $82,587.03 |
| [2013.csv](2013.csv) | Development validation | 17–18 | 171 | 15 | $1,821.12 | $255,732.46 |
| 2015 HC-181 | Previously examined external diagnostic | 19–20 | 168 | — | — | — |

Each row represents one person-year. Summaries are unweighted. Survey weights are used only for eligibility. No original survey identifiers or 2015 records are exported. Use 2011 for fitting and 2013 for development comparisons. The 2015 group has informed project decisions and cannot serve as a new blind evaluation.

## Reproduction and checks

Download the SAS transport ZIP for each public-use file. From the ML repository root, run the command below with the local archive paths. The builder verifies the expected panels, participant uniqueness, cross-cohort separation and reserved cohort size before writing CSVs. It prints a hash of sorted 2015 panel/person keys to verify cohort membership. For the prepared data this SHA-256 is `bcb15d96cd81d3f91d20210d63883808d44569ae2953df0e828ea036d2a65ec1`.

```sh
python scripts/prepare_meps_development.py --zip2011 h147ssp.zip --zip2013 h163ssp.zip --zip2015 h181ssp.zip
```

The builder converts published whole-dollar charges using the 2015 annual-average medical-care CPI divided by the survey year's index, then rounds to cents. Annual indices are the arithmetic means of 12 monthly US city average, unadjusted medical-care CPI-U values: 400.2575 (2011), 425.1345 (2013) and 446.75208333 (2015). This is a general medical price adjustment, not a Northeast-specific billed-charge index. [BLS series CUUR0000SAM](https://data.bls.gov/timeseries/CUUR0000SAM)

The original MLv2 training entry point uses the synthetic benchmark, a random split and a strictly positive charge check. It is separate from this preparation workflow. Future MEPS training must preserve zero-dollar rows and the year-based split.

Survey definitions and public-use documentation: [2011 HC-147](https://meps.ahrq.gov/mepsweb/data_stats/download_data/pufs/h147/h147doc.shtml), [2013 HC-163](https://meps.ahrq.gov/data_stats/download_data/pufs/h163/h163doc.shtml), [2015 HC-181](https://meps.ahrq.gov/data_stats/download_data/pufs/h181/h181doc.shtml).
