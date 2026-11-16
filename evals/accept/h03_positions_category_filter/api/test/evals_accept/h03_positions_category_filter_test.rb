# frozen_string_literal: true

require "test_helper"

class H03PositionsCategoryFilterTest < ActiveSupport::TestCase
  setup do
    @org = create(:organization)
    @refacciones = create(:product_category, organization: @org)
    @servicios = create(:product_category, organization: @org)
    @mecanico = position("Mecánico", @refacciones)
    @asesor = position("Asesor", @servicios)
    @almacenista = position("Almacenista")
  end

  test "product_category_id keeps the positions with a commission rule on that category" do
    assert_equal [ @mecanico.id ], ids(list(product_category_id: @refacciones.id))
    assert_equal [ @asesor.id ], ids(list(product_category_id: @servicios.id))
  end

  test "without product_category_id every position is listed" do
    assert_equal [ @almacenista.id, @asesor.id, @mecanico.id ].sort, ids(list({})).sort
  end

  test "a request filtered by one category is not answered from another category's cached page" do
    original = Rails.cache
    Rails.cache = ActiveSupport::Cache::MemoryStore.new
    Position.where(organization_id: @org.id).update_all(updated_at: 1.day.ago.change(usec: 0))

    assert_equal [ @mecanico.id ], ids(list(product_category_id: @refacciones.id))
    assert_equal [ @asesor.id ], ids(list(product_category_id: @servicios.id))
  ensure
    Rails.cache = original
  end

  private

  def list(params)
    Positions::IndexService.call(
      scope: Position.where(organization_id: @org.id), params: params, organization_id: @org.id
    )
  end

  def ids(result)
    result[:data].map { |row| row[:id] }
  end

  def position(name, category = nil)
    position = Position.create!(organization: @org, name: name)
    if category
      rule = PositionCommissionRule.create!(organization: @org, position: position, commission_type: "percentage",
                                            commission_value: 5)
      rule.position_commission_rule_categories.create!(product_category: category)
    end
    position
  end
end
