# Host the demo

The public demo runs at https://voltedge.streamlit.app. These steps host your own copy.

VoltEdge runs as one process. If `VOLTEDGE_API_URL` is empty, the dashboard starts the API
itself on a private local port. No accounts, keys, or database are needed.

## Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with the GitHub account that owns the repository or fork.
2. Select **Create app**, then choose to deploy from GitHub.
3. Enter the repository, for example `djv1234/VoltEdge` or your fork, the branch `main`, and the main file `app.py`.
4. Optionally choose a custom subdomain.
5. Open **Advanced settings** and select Python 3.13. Leave the secrets empty.
6. Select **Deploy**. The first start installs all packages, so it takes longer than later ones.

New commits on `main` update the app. If a page shows an error after an update, reboot the app
from its menu, so that the built-in API also restarts.

## What to expect

* **Sleep.** Apps [without traffic for 12 hours go to
  sleep](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app). Any
  visitor can wake them with one click.
* **Resources.** Streamlit allows between 690 MB and 2.7 GB of memory per app. VoltEdge used
  about 300 MB in a local test.
* **Speed.** Shared cluster schedules may take several seconds. At most two are solved at the
  same time, and repeated requests are cached.
* **Storage.** Recent schedules are kept in a temporary SQLite file that all visitors share.
  It is deleted when the app restarts.
* **Data.** The demo uses simulated prices, labeled on each scheduling page. The results page
  shows the backtest on real prices. Adding an `EIA_API_KEY` secret switches CAISO to live
  data. Check [CAISO's terms](https://www.caiso.com/privacy-terms-of-use) before showing its
  prices publicly.
