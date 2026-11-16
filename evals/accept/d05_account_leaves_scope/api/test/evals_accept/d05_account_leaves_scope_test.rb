# frozen_string_literal: true

require "test_helper"

class D05AccountLeavesScopeTest < ActiveSupport::TestCase
  setup do
    @org = create(:organization)
    @activo = account("1000", "Activo", "asset", "debit")
    @bancos = account("1100", "Bancos", "asset", "debit", parent: @activo)
    @pasivo = account("2000", "Pasivo", "liability", "credit")
  end

  test "returns the accounts no other account has as parent" do
    assert_equal %w[1100 2000], Account.for_organization(@org).leaves.map(&:code).sort
  end

  test "is a relation that chains with other scopes" do
    assert_kind_of ActiveRecord::Relation, Account.leaves
    assert_equal %w[1100 2000], Account.for_organization(@org).leaves.ordered.pluck(:code)
  end

  test "a parent stops being a leaf once it gets a child" do
    account("2100", "Proveedores", "liability", "credit", parent: @pasivo)

    assert_equal %w[1100 2100], Account.for_organization(@org).leaves.ordered.pluck(:code)
  end

  private

  def account(code, name, type, normal_balance, parent: nil)
    Account.create!(organization: @org, code: code, name: name, account_type: type,
                    normal_balance: normal_balance, parent: parent)
  end
end
