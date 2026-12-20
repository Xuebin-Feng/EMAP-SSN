# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

WEB_PLUGIN = {
    "api_version": 1,
    "id": "dca",
    "backend": "web_ui.dca.dca_backend",
    "register": "register_backend",
    "pages": [
        {
            "path": "/dca.html",
            "label": "MSA & DCA Studio",
            "client": "dca",
            "themed": True,
            "initial_state": False,
            "i18n": {
                "context": "DcaPage",
                "files": [
                    "web_ui/dca/dca.html",
                    "web_ui/dca/dca_app.js",
                    "web_ui/dca/dca_msa.js",
                    "web_ui/dca/dca_heatmap.js",
                ],
            },
        },
    ],
}
