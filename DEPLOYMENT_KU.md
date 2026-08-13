# KU deployment checklist

Do not copy or deploy this project to a KU system without explicit permission from the project owner and approval from the relevant system administrator.

Before deployment, confirm:

- approved hosting platform and named technical owner;
- KU authentication and authorised user group;
- HTTPS termination;
- whether the Televet files are classified as general or sensitive research data;
- upload-size limit (currently 500 MB in `.streamlit/config.toml`);
- temporary-file, log, backup and retention behaviour;
- CPU/RAM and concurrent-user limits;
- antivirus/malware scanning expectations for uploads;
- update and rollback procedure;
- version shown in every downloaded result;
- validation status and mandatory screening disclaimer.

Recommended architecture:

`Browser -> KU authentication/HTTPS reverse proxy -> Streamlit container -> temporary per-run storage`

The app itself does not intentionally retain the original upload after analysis. The generated ZIP is returned to the user. Infrastructure-level logging, snapshots and backups are outside the app and must be configured by KU.

