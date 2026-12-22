# Feature columns

| Column | Owner | Meaning |
| --- | --- | --- |
| tenure_months | billing | Months since first paid invoice |
| monthly_charges | billing | Current monthly charge, USD |
| support_tickets | support | Tickets opened in the last 90 days |
| last_login_days | product | Days since last login |
| contract | billing | month / one_year / two_year |
| plan | billing | basic / plus / pro |
| region | ops | Sales region |
| payment_method | billing | card / bank / check |
| noise_a..noise_d | experiments | Legacy experiment features (candidates for removal) |
