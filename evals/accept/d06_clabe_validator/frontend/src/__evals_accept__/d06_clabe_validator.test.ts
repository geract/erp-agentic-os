import { isValidClabe } from '@/utils/clabe'

describe('isValidClabe', () => {
    it('accepts 18 digits whose last digit is the 3-7-1 control digit', () => {
        expect(isValidClabe('002010077777777771')).toBe(true)
        expect(isValidClabe('072180012345678907')).toBe(true)
    })

    it('accepts a control digit of 0 ((10 - sum mod 10) mod 10)', () => {
        expect(isValidClabe('014180600123456180')).toBe(true)
    })

    it('rejects a wrong control digit', () => {
        expect(isValidClabe('002010077777777772')).toBe(false)
        expect(isValidClabe('014180600123456181')).toBe(false)
    })

    it('rejects anything that is not exactly 18 digits', () => {
        expect(isValidClabe('00201007777777777')).toBe(false)
        expect(isValidClabe('0020100777777777710')).toBe(false)
        expect(isValidClabe('002 010 077777777771')).toBe(false)
        expect(isValidClabe('00201007777777777A')).toBe(false)
        expect(isValidClabe('')).toBe(false)
    })
})
