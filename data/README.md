# Data provenance

Run `make data` in the repository root. The first run downloads the UCI archive, reads the named XLS member and verifies SHA-256 before creating the immutable workbook in `data/raw/`. Later runs verify the cache. A checksum mismatch stops ingestion. An existing official ZIP can also be supplied with `scripts/local credit-risk data --archive path/to/source.zip`.

The reader locates the actual ID/LIMIT_BAL/PAY_0 header beneath the workbook's X/Y aliases. It validates all 25 observed columns, numeric types, customer identity, target labels and code ranges. Parquet partitions preserve customer IDs as indexes. Each financial partition contains 19 inputs and the target. Matching audit partitions contain the four demographic variables. Demographic audit files never enter estimator fitting. The split recipe records the workbook hash and the configured seed and fractions.

I-Cheng Yeh, *Default of Credit Card Clients*, UCI Machine Learning Repository, CC BY 4.0. The collection covers Taiwan in 2005. The analytical tables and figures here are derived from that dataset. Raw and processed customer-level data are excluded from Git. [Dataset and licence](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) · [Persistent identifier](https://doi.org/10.24432/C55S3H) · [Field dictionary](../docs/data_dictionary.md)
