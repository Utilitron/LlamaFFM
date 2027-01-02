# Releasing LlamaFFM

## Once: set up Maven Central

1. Sign in at [central.sonatype.com](https://central.sonatype.com), with the Google account. Open *View Namespaces* from the menu under your name, and check that `io.github.utilitron` is there and verified. If it is not:
   1. Press *Add Namespace*, enter `io.github.utilitron` and submit it.
   2. Copy the namespace's *Verification Key* from its card.
   3. On GitHub, as `Utilitron`, create a public, empty repository named exactly that key.
   4. Press *Verify Namespace*, then *Confirm*. It changes to *Verification Pending*, and to *Verified* once Sonatype has found the repository, usually within minutes.
   5. Delete the repository again.

   Only a GitHub sign-in verifies `io.github.utilitron` by itself. [Sonatype's guide](https://central.sonatype.org/register/namespace/) has the details.
2. Create a user token on the account page. It has a username and a password.
3. Create a signing key, and publish its public half:
   ```bash
   gpg --full-generate-key                                  # RSA, 4096 bits, with a passphrase
   gpg --list-secret-keys --keyid-format long               # shows the key id
   gpg --keyserver keyserver.ubuntu.com --send-keys KEY_ID
   gpg --armor --export-secret-keys KEY_ID > signing-key.asc
   ```
   Keep a backup of the key and its passphrase, and delete `signing-key.asc` after the next step.
4. In both repositories, LlamaFFM and LlamaFFM-SpringAI, create an environment called `maven-central` under *Settings > Environments*, and add these secrets to it:

   | Secret | Value |
   |--------|-------|
   | `CENTRAL_USERNAME` | Username of the user token |
   | `CENTRAL_PASSWORD` | Password of the user token |
   | `MAVEN_GPG_KEY` | Contents of `signing-key.asc` |
   | `MAVEN_GPG_PASSPHRASE` | Passphrase of the key |

5. Run the workflow [Check release setup](.github/workflows/check-release-setup.yml) in both repositories. It checks the key and the token without uploading anything. Run it again after you replace one. If the key is a new one, change its fingerprint in the workflow first.

## Every release

1. Set the release version in `pom.xml` (without `-SNAPSHOT`), merge it, and tag the commit, such as `v1.1.0`.
2. Run the workflow [Upload release to Maven Central](.github/workflows/release.yml) on the tag. It tests on every platform, builds the jar, signs it and uploads it. The jar does not contain llama.cpp.
3. Look at the upload under *Publish > Deployments* on central.sonatype.com, and press **Publish**. A published version can never be changed or deleted.
4. Update the version in the README's install steps. For 1.1.0, merge [pull request 28](https://github.com/Utilitron/LlamaFFM/pull/28), which rewrites them for Maven Central.
5. Set `pom.xml` to the next version with `-SNAPSHOT`, such as `1.2.0-SNAPSHOT`, and merge it.
6. Release LlamaFFM-SpringAI after it, because it depends on LlamaFFM.

To see what a release contains without uploading anything, set `MAVEN_GPG_KEY` and `MAVEN_GPG_PASSPHRASE` and run `mvn clean verify -Prelease,central`.
