"""Verified certificate fallback for this Windows host's malformed system trust store.

The default Windows store currently contains an invalid ASN.1 certificate. Keep
normal platform verification when it works. On its SSL error, use certifi roots
for HTTPS verification, without disabling certificate checks.
"""
import ssl

import certifi

_original = ssl.create_default_context


def create_default_context(*args, **kwargs):
    try:
        return _original(*args, **kwargs)
    except ssl.SSLError:
        kwargs = dict(kwargs)
        if kwargs.get('cafile') is None:
            kwargs['cafile'] = certifi.where()
        return _original(*args, **kwargs)


if not hasattr(ssl, '_complextr329_original_context'):
    ssl._complextr329_original_context = _original
    ssl.create_default_context = create_default_context
