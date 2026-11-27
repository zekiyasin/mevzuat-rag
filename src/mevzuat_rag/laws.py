"""The laws in the corpus. Add a row here to index another law."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Law:
    no: str  # Kanun numarası, e.g. "4857"
    short: str  # Citation abbreviation, e.g. "İşK"
    name: str
    tertip: int = 5  # Düstur tertip; 5 for laws after 1960

    @property
    def source_url(self) -> str:
        """Plain-HTML law text (what the mevzuat.gov.tr page embeds in an iframe)."""
        return (
            "https://www.mevzuat.gov.tr/anasayfa/MevzuatFihristDetayIframe"
            f"?MevzuatTur=1&MevzuatNo={self.no}&MevzuatTertip={self.tertip}"
        )

    @property
    def page_url(self) -> str:
        """Human-facing page, used in citations."""
        return (
            "https://www.mevzuat.gov.tr/mevzuat"
            f"?MevzuatNo={self.no}&MevzuatTur=1&MevzuatTertip={self.tertip}"
        )


LAWS: list[Law] = [
    Law("4857", "İşK", "İş Kanunu"),
    Law("6098", "TBK", "Türk Borçlar Kanunu"),
    Law("4721", "TMK", "Türk Medeni Kanunu"),
    Law("6698", "KVKK", "Kişisel Verilerin Korunması Kanunu"),
    Law("6502", "TKHK", "Tüketicinin Korunması Hakkında Kanun"),
    Law("6102", "TTK", "Türk Ticaret Kanunu"),
]
