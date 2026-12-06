import pytest
import tempfile
from pathlib import Path
from backend.cli.auth.credentials import CredentialsManager, StoredCredentials
from datetime import datetime

def test_credentials_save_and_load():
    """Save credentials, then load them back"""
    
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = CredentialsManager()
        manager.cred_dir = Path(tmpdir)
        manager.cred_file = Path(tmpdir) / "creds.encrypted"
        manager.key_file = Path(tmpdir) / ".key"
        
        # Save
        creds = StoredCredentials(
            nvidia_api_key="test-key-12345",
            created_at=datetime.utcnow().isoformat()
        )
        
        assert manager.save_credentials(creds)
        assert manager.cred_file.exists()
        
        # Load
        loaded = manager.load_credentials()
        assert loaded is not None
        assert loaded.nvidia_api_key == "test-key-12345"

def test_credentials_encrypted():
    """Credentials are actually encrypted (not plaintext)"""
    
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = CredentialsManager()
        manager.cred_dir = Path(tmpdir)
        manager.cred_file = Path(tmpdir) / "creds.encrypted"
        manager.key_file = Path(tmpdir) / ".key"
        
        creds = StoredCredentials(
            nvidia_api_key="secret-key-12345",
            created_at=datetime.utcnow().isoformat()
        )
        
        manager.save_credentials(creds)
        
        # Read raw file
        with open(manager.cred_file, "rb") as f:
            raw_data = f.read()
        
        # Should NOT contain plaintext key
        assert b"secret-key-12345" not in raw_data

def test_credentials_clear():
    """Clear credentials removes files"""
    
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = CredentialsManager()
        manager.cred_dir = Path(tmpdir)
        manager.cred_file = Path(tmpdir) / "creds.encrypted"
        manager.key_file = Path(tmpdir) / ".key"
        
        # Save
        creds = StoredCredentials(
            nvidia_api_key="test-key",
            created_at=datetime.utcnow().isoformat()
        )
        manager.save_credentials(creds)
        assert manager.cred_file.exists()
        
        # Clear
        assert manager.clear_credentials()
        assert not manager.cred_file.exists()
        assert not manager.key_file.exists()

def test_is_authenticated():
    """Check authentication status"""
    
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = CredentialsManager()
        manager.cred_dir = Path(tmpdir)
        manager.cred_file = Path(tmpdir) / "creds.encrypted"
        manager.key_file = Path(tmpdir) / ".key"
        
        # No credentials
        assert not manager.is_authenticated()
        
        # Save credentials
        creds = StoredCredentials(
            nvidia_api_key="test-key",
            created_at=datetime.utcnow().isoformat()
        )
        manager.save_credentials(creds)
        
        # Now authenticated
        assert manager.is_authenticated()
